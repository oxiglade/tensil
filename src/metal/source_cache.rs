use super::prefill;
use cubecl_core::Compiler;
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use sha2::{Digest, Sha256};
use std::ffi::{c_void, CStr, CString};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
use std::path::Path;
use std::sync::atomic::AtomicUsize;

pub(super) static LOWERINGS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

pub(super) fn receipts() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("TENSIL_VTAG_RECEIPTS").is_some_and(|v| v == "1"))
}

macro_rules! trace {
    ($($arg:tt)*) => {
        if receipts() {
            eprintln!($($arg)*);
        }
    };
}

fn receipt(route: &str, w: &CStr, r: &CStr, pair: *mut c_void) {
    trace!(
        "vtags {route} writer={:x} reader={:x} native_ok={}",
        Sha256::digest(w.to_bytes()),
        Sha256::digest(r.to_bytes()),
        !pair.is_null()
    );
}

unsafe extern "C" {
    fn tensil_metal_source_identity(
        writer: *const c_void,
        reader: *const c_void,
        compiler: *const c_void,
        bytes: *mut u8,
        capacity: usize,
    ) -> usize;
    #[cfg(target_os = "macos")]
    fn tensil_metal_private_acl(fd: i32) -> bool;
}

pub(super) fn identity() -> Option<[u8; 32]> {
    let mut bytes = [0; 4096];
    let n = unsafe {
        tensil_metal_source_identity(
            prefill::tag_source as *const c_void,
            prefill::source as *const c_void,
            CppCompiler::<Metal>::compile as *const c_void,
            bytes.as_mut_ptr(),
            bytes.len(),
        )
    };
    (n != 0).then(|| Sha256::digest(&bytes[..n]).into())
}

fn private_acl(file: &File) -> bool {
    #[cfg(target_os = "macos")]
    unsafe {
        tensil_metal_private_acl(file.as_raw_fd())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
        cfg!(test)
    }
}

fn open(dir: &File, name: &CStr, flags: i32) -> io::Result<File> {
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            name.as_ptr(),
            flags | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
            0o600,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

pub(super) fn directory() -> Option<File> {
    let home = std::env::var_os("HOME")?;
    unsafe { walk(Path::new(&home), libc::getuid(), libc::geteuid()) }
}

fn walk(home: &Path, uid: u32, euid: u32) -> Option<File> {
    if uid != euid || !home.is_absolute() {
        return None;
    }
    let mut dir = File::open("/").ok()?;
    let parts = home.as_os_str().as_bytes().split(|&b| b == b'/');
    for part in parts.filter(|p| !p.is_empty()) {
        if part == b"." || part == b".." {
            return None;
        }
        dir = open(&dir, &CString::new(part).ok()?, libc::O_DIRECTORY).ok()?;
        let m = dir.metadata().ok()?;
        if (m.uid() != uid && m.uid() != 0)
            || (m.mode() & 0o022 != 0 && !(m.uid() == 0 && m.mode() & 0o1000 != 0))
            || !private_acl(&dir)
        {
            return None;
        }
    }
    if dir.metadata().ok()?.uid() != uid {
        return None;
    }
    for name in [c"Library", c"Caches", c"tensil", c"metal-source-v1"] {
        dir = match open(&dir, name, libc::O_DIRECTORY) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), 0o700) };
                open(&dir, name, libc::O_DIRECTORY).ok()?
            }
            other => other.ok()?,
        };
        let m = dir.metadata().ok()?;
        if m.uid() != uid || m.mode() & 0o022 != 0 || !private_acl(&dir) {
            return None;
        }
        if (name == c"tensil" || name == c"metal-source-v1") && m.mode() & 0o7777 != 0o700 {
            return None;
        }
    }
    Some(dir)
}

const MAGIC: &[u8; 8] = b"TMSL0001";
const MAX_SOURCE: usize = 1 << 20;
const TEMP: &CStr = c".publishing";
type Hash = [u8; 32];

struct Slot<'a> {
    name: &'static CStr,
    key: Hash,
    approved: &'a [Hash],
}

impl Slot<'_> {
    fn accepts(&self, source: &[u8]) -> bool {
        !source.is_empty()
            && source.len() <= MAX_SOURCE
            && self.approved.contains(&Sha256::digest(source).into())
    }

    fn checksum(&self, source: &[u8]) -> Hash {
        Sha256::new()
            .chain_update(self.key)
            .chain_update(source)
            .finalize()
            .into()
    }

    fn read(&self, dir: &File) -> Option<CString> {
        let mut file = open(dir, self.name, libc::O_RDONLY).ok()?;
        if !private_file(&file) {
            return None;
        }
        let mut header = [0; 8 + 32 + 4 + 32];
        file.read_exact(&mut header).ok()?;
        let len = u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize;
        if &header[..8] != MAGIC || header[8..40] != self.key || len > MAX_SOURCE {
            return None;
        }
        let mut source = Vec::with_capacity(len + 1);
        file.take(len as u64 + 1).read_to_end(&mut source).ok()?;
        if source.len() != len || self.checksum(&source) != header[44..] || !self.accepts(&source) {
            return None;
        }
        std::str::from_utf8(&source).ok()?;
        CString::new(source).ok()
    }

    fn publish(&self, dir: &File, source: &[u8]) -> io::Result<()> {
        let mut file = open(dir, TEMP, libc::O_CREAT | libc::O_WRONLY | libc::O_EXCL)?;
        if !private_file(&file) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        file.write_all(MAGIC)?;
        file.write_all(&self.key)?;
        file.write_all(&(source.len() as u32).to_le_bytes())?;
        file.write_all(&self.checksum(source))?;
        file.write_all(source)?;
        let fd = dir.as_raw_fd();
        if unsafe { libc::renameat(fd, TEMP.as_ptr(), fd, self.name.as_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

fn private_file(file: &File) -> bool {
    file.metadata().is_ok_and(|m| {
        m.is_file()
            && m.uid() == unsafe { libc::getuid() }
            && m.nlink() == 1
            && m.mode() & 0o7777 == 0o600
            && private_acl(file)
    })
}

fn remove(dir: &File, name: &CStr) {
    unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) };
}

fn slots(image: Hash, approved: [&[Hash]; 2]) -> [Slot<'_>; 2] {
    let slot = |name: &'static CStr, recipe: &[u8], approved| {
        let mut hash = Sha256::new();
        for field in [
            MAGIC.as_slice(), &image, std::env::consts::ARCH.as_bytes(),
            b"d39427924d8c2536a525eb0486d4a7571c49c6b2;metal;CppCompiler<Metal>:default;unchecked,u32,no_debug;macros:none",
            name.to_bytes(), recipe,
        ] {
            hash.update((field.len() as u64).to_le_bytes());
            hash.update(field);
        }
        Slot {
            name,
            key: hash.finalize().into(),
            approved,
        }
    };
    [
        slot(
            c"writer",
            b"post_vtags;256;0:f32,1:f32,2:f32,5:u8",
            approved[0],
        ),
        slot(
            c"reader",
            b"prefill8;128;0:f32,1:f32,2:f32,3:f32,4:u32,5:u8;cap:u32=520,scan4=true,vtags=true",
            approved[1],
        ),
    ]
}

fn prepare(
    cache: Option<(File, [Slot<'_>; 2])>,
    lower: impl FnOnce() -> crate::Result<[CString; 2]>,
    mut install: impl FnMut(&CStr, &CStr) -> *mut c_void,
) -> crate::Result<*mut c_void> {
    // One nonblocking lock covers rejection and publication, including the single crash leftover.
    let cache = cache.filter(|(dir, _)| unsafe {
        let locked = libc::flock(dir.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0;
        if !locked {
            let reason = match io::Error::last_os_error().kind() {
                io::ErrorKind::WouldBlock => "would-block",
                _ => "lock-error",
            };
            trace!("vtags bypass {reason}");
        }
        locked
    });
    if let Some((dir, [writer, reader])) = &cache {
        remove(dir, TEMP);
        if let (Some(w), Some(r)) = (writer.read(dir), reader.read(dir)) {
            let pair = install(&w, &r);
            receipt("disk", &w, &r, pair);
            if !pair.is_null() {
                return Ok(pair);
            }
            remove(dir, writer.name);
            remove(dir, reader.name);
            trace!("vtags retry");
        } else {
            trace!("vtags miss");
        }
    }
    let sources = lower()?;
    let pair = install(&sources[0], &sources[1]);
    receipt("fresh", &sources[0], &sources[1], pair);
    if let Some((dir, slots)) = cache {
        let entries = slots.iter().zip(&sources);
        if !pair.is_null()
            && entries
                .clone()
                .all(|(slot, src)| slot.accepts(src.as_bytes()))
        {
            for (slot, src) in entries {
                let published = slot.publish(&dir, src.as_bytes()).is_ok();
                trace!(
                    "vtags publish {} ok={published}",
                    slot.name.to_str().unwrap()
                );
                if !published {
                    remove(&dir, TEMP);
                    break;
                }
            }
        }
    }
    Ok(pair)
}

// Remove this adapter when CubeCL orders both Metal builtins and their component reads.
fn fixed_pair(writer: CString, reader: CString) -> crate::Result<[CString; 2]> {
    let unknown = || crate::Error::Device("unexpected Metal V-tag source");
    let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    if digest(writer.as_bytes())
        != "dd6c49f9a3712da66086c4a7b41884cbba4c94b9adbb4f6553aab9a578882f0a"
    {
        return Err(unknown());
    }
    // Index bits: 1 swaps the trailing parameters, 2 swaps the x/y temporary names.
    let variants = [
        "30d95d2767ea7579d7e5bbef3ae5b5848a40ad64887e5985a5f1798c1a73417e",
        "be760ccb051674d26927754f9624ba3eadaa35beffc9bf7f767aa7f01dec2e57",
        "de39d6aee9fddfeab4a6226ff040ccd20857cd2f578dd990380b3b76724ac62c",
        "057d40b41fd6acd3035681a6a3f41c2d97577f7f7a2df2fd71843a1a2edbc4a9",
    ];
    let [thread, group, y, x] = ["v9582", "v9583", "v9584", "v9585"];
    let input = digest(reader.as_bytes());
    let order = variants
        .iter()
        .position(|&s| s == input)
        .ok_or_else(unknown)?;
    if order == 0 {
        return Ok([writer, reader]);
    }
    let mut source = reader.into_string().map_err(|_| unknown())?;
    if order & 1 != 0 {
        let (params, _) = source.split_once(") {").ok_or_else(unknown)?;
        let (rest, last) = params.rsplit_once(", ").ok_or_else(unknown)?;
        let (buffers, first) = rest.rsplit_once(", ").ok_or_else(unknown)?;
        source.replace_range(buffers.len() + 2..params.len(), &format!("{last}, {first}"));
    }
    let mut source = source.into_bytes();
    for id in source.split_mut(|b| !b.is_ascii_alphanumeric()) {
        if order & 1 != 0 && id == thread.as_bytes() {
            id.copy_from_slice(group.as_bytes());
        } else if order & 1 != 0 && id == group.as_bytes() {
            id.copy_from_slice(thread.as_bytes());
        } else if order & 2 != 0 && id == y.as_bytes() {
            id.copy_from_slice(x.as_bytes());
        } else if order & 2 != 0 && id == x.as_bytes() {
            id.copy_from_slice(y.as_bytes());
        }
    }
    if digest(&source) != variants[0] {
        return Err(unknown());
    }
    Ok([writer, CString::new(source).map_err(|_| unknown())?])
}

// Only the installed pair qualifies, never the alternate inputs to fixed_pair.
const WRITER: &[Hash] = &[[
    0xdd, 0x6c, 0x49, 0xf9, 0xa3, 0x71, 0x2d, 0xa6, 0x60, 0x86, 0xc4, 0xa7, 0xb4, 0x18, 0x84, 0xcb,
    0xba, 0x4c, 0x94, 0xb9, 0xad, 0xbb, 0x4f, 0x65, 0x53, 0xaa, 0xb9, 0xa5, 0x78, 0x88, 0x2f, 0x0a,
]];
const READER: &[Hash] = &[[
    0x30, 0xd9, 0x5d, 0x27, 0x67, 0xea, 0x75, 0x79, 0xd7, 0xe5, 0xbb, 0xef, 0x3a, 0xe5, 0xb5, 0x84,
    0x8a, 0x40, 0xad, 0x64, 0x88, 0x7e, 0x59, 0x85, 0xa5, 0xf1, 0x79, 0x8c, 0x1a, 0x73, 0x41, 0x7e,
]];

pub(super) fn v_tags() -> crate::Result<*mut c_void> {
    let approved = [WRITER, READER];
    trace!("vtags post_vtags prefill8 cap=520 scan4=true reg=false");
    let cache = if approved.iter().any(|set| set.is_empty()) {
        trace!("vtags bypass unproved");
        None
    } else if let Some(image) = timed_identity() {
        directory()
            .map(|dir| (dir, slots(image, approved)))
            .or_else(|| {
                trace!("vtags bypass directory");
                None
            })
    } else {
        trace!("vtags bypass identity");
        None
    };
    fn timed_identity() -> Option<Hash> {
        let start = receipts().then(std::time::Instant::now);
        let image = identity()?;
        if let Some(start) = start {
            let ns = start.elapsed().as_nanos();
            eprintln!(
                "vtags identity={:x} ns={ns}",
                sha2::digest::Output::<Sha256>::from(image)
            );
        }
        Some(image)
    }
    prepare(
        cache,
        || {
            fixed_pair(
                super::optional_source(c"post_vtags", prefill::tag_source())?
                    .ok_or(crate::Error::Device("V-tag writer unavailable"))?,
                super::optional_source(c"prefill8_vtags", prefill::source(520, true, false, true))?
                    .ok_or(crate::Error::Device("V-tag reader unavailable"))?,
            )
        },
        |writer, reader| unsafe {
            super::tensil_metal_vtags_generated(writer.as_ptr(), reader.as_ptr())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::{symlink, DirBuilderExt, PermissionsExt};
    use std::ptr::{dangling_mut, null_mut};

    #[test]
    fn generated_pair_matches_pinned_sources() -> crate::Result<()> {
        let writer = prefill::tag_source()?;
        let reader = prefill::source(520, true, false, true)?;
        let [w, r] = fixed_pair(writer, reader)?.map(|s| Hash::from(Sha256::digest(s.as_bytes())));
        assert_eq!(WRITER, [w]);
        assert_eq!(READER, [r]);
        Ok(())
    }

    #[cfg(tensil_metal_test_hooks)]
    #[test]
    fn signed_private_home() {
        unsafe extern "C" {
            fn warm_probe(
                w: *const c_void,
                r: *const c_void,
                c: *const c_void,
                hash: *mut u8,
            ) -> bool;
        }
        let mut hash = [0; 20];
        assert!(unsafe {
            warm_probe(
                prefill::tag_source as *const c_void,
                prefill::source as *const c_void,
                CppCompiler::<Metal>::compile as *const c_void,
                hash.as_mut_ptr(),
            )
        });
        let expected = std::env::var("PROBE_CDHASH").unwrap();
        assert_eq!(expected.len(), 40);
        for (i, byte) in hash.iter().enumerate() {
            assert_eq!(format!("{byte:02x}"), expected[2 * i..2 * i + 2]);
        }
        let dir = directory().unwrap();
        let other = directory().unwrap();
        let lock =
            |file: &File| unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(lock(&dir), 0);
        assert_eq!(lock(&other), -1);
        assert_eq!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock);
    }

    #[test]
    fn private_roots_only() {
        let uid = unsafe { libc::getuid() };
        let home = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("tensil-home-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&home).unwrap();
        let check = |path: &Path| walk(path, uid, uid).is_some();
        assert!(!check(Path::new("")));
        assert!(!check(Path::new("relative")));
        assert!(!check(&home.join(".")));
        assert!(!check(&home.join("..")));
        assert!(walk(&home, uid, uid ^ 1).is_none());
        assert!(walk(&home, uid ^ 1, uid ^ 1).is_none());
        fs::set_permissions(&home, fs::Permissions::from_mode(0o770)).unwrap();
        assert!(!check(&home));
        fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
        symlink(&home, home.join("Library")).unwrap();
        assert!(!check(&home));
        fs::remove_file(home.join("Library")).unwrap();
        assert!(check(&home));
        fs::set_permissions(
            home.join("Library/Caches/tensil"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        assert!(!check(&home));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn only_a_complete_approved_pair_skips_lowering() {
        let uid = unsafe { libc::getuid() };
        let home = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("tensil-pair-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&home).unwrap();
        let root = home.join("Library/Caches/tensil/metal-source-v1");
        let writer = root.join("writer");
        let reader = root.join("reader");
        let w = [Sha256::digest(b"w").into()];
        let r = [Sha256::digest(b"r").into(), Sha256::digest(b"other").into()];
        let cache = |build| Some((walk(&home, uid, uid).unwrap(), slots([build; 32], [&w, &r])));
        let fresh = || Ok([c"w".into(), c"r".into()]);
        let install = |a: &CStr, b: &CStr| {
            assert_eq!((a, b), (c"w", c"r"));
            dangling_mut()
        };
        let fill = |build| {
            let mut lowered = false;
            prepare(
                cache(build),
                || {
                    lowered = true;
                    fresh()
                },
                install,
            )
            .unwrap();
            assert!(lowered);
            prepare(cache(build), || panic!("expected a hit"), install).unwrap();
        };
        prepare(cache(1), fresh, |_, _| null_mut()).unwrap();
        assert!(!writer.exists() && !reader.exists());
        prepare(
            cache(1),
            || Ok([c"w".into(), c"unknown".into()]),
            |_, _| dangling_mut(),
        )
        .unwrap();
        assert!(!writer.exists() && !reader.exists());
        fill(1);
        fill(2);
        fill(1);
        let bytes = fs::read(&reader).unwrap();
        for i in [0, 8, 43, 44, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[i] ^= 128;
            fs::write(&reader, bad).unwrap();
            fill(1);
        }
        fs::write(&reader, [&bytes[..], b"extra"].concat()).unwrap();
        fill(1);
        fs::write(&reader, &bytes[..bytes.len() - 1]).unwrap();
        fill(1);
        fs::hard_link(&reader, root.join("link")).unwrap();
        fill(1);
        fs::rename(&reader, root.join("target")).unwrap();
        symlink(root.join("target"), &reader).unwrap();
        fill(1);
        assert_eq!(fs::read(root.join("target")).unwrap(), bytes);
        fs::remove_file(&reader).unwrap();
        let fifo = CString::new(reader.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        fill(1);
        fs::set_permissions(&writer, fs::Permissions::from_mode(0o644)).unwrap();
        fill(1);
        fs::write(root.join(".publishing"), b"partial").unwrap();
        for success in [true, false] {
            let mut calls = 0;
            let pair = prepare(
                cache(1),
                || Ok([c"w".into(), c"other".into()]),
                |_, b| {
                    calls += 1;
                    if calls == 1 {
                        assert_eq!(b, if success { c"r" } else { c"other" });
                        std::thread::scope(|s| {
                            s.spawn(|| fill_while_locked(cache(1))).join().unwrap();
                        });
                        null_mut()
                    } else {
                        assert!(!writer.exists() && !reader.exists());
                        assert_eq!(b, c"other");
                        if success {
                            dangling_mut()
                        } else {
                            null_mut()
                        }
                    }
                },
            )
            .unwrap();
            assert_eq!(calls, 2);
            assert_eq!(!pair.is_null(), success);
            assert_eq!(writer.exists(), success);
            assert_eq!(reader.exists(), success);
            assert!(!root.join(".publishing").exists());
        }
        fs::remove_dir_all(home).unwrap();
    }

    fn fill_while_locked(cache: Option<(File, [Slot<'_>; 2])>) {
        let dir = cache.as_ref().unwrap().0.try_clone().unwrap();
        let writer = open(&dir, c"writer", libc::O_RDONLY)
            .unwrap()
            .metadata()
            .unwrap();
        let mut lowered = false;
        prepare(
            cache,
            || {
                lowered = true;
                Ok([c"w".into(), c"r".into()])
            },
            |_, _| dangling_mut(),
        )
        .unwrap();
        assert!(lowered);
        assert_eq!(
            open(&dir, c"writer", libc::O_RDONLY)
                .unwrap()
                .metadata()
                .unwrap()
                .ino(),
            writer.ino()
        );
    }
}
