use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_PTX: usize = 16 << 20;
const HEADER: usize = 32 + 8 + 32;

pub(super) struct Entry {
    dir: File,
    root: PathBuf,
    key: [u8; 32],
    name: CString,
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

fn directory(root: &Path) -> Option<File> {
    let uid = unsafe { libc::geteuid() };
    if uid != unsafe { libc::getuid() } || !root.is_absolute() {
        return None;
    }
    let mut dir = File::open("/").ok()?;
    let private = Path::new("tensil/nvrtc-v1");
    for (part, own) in root
        .components()
        .skip(1)
        .map(|p| (p, false))
        .chain(private.components().map(|p| (p, true)))
    {
        let Component::Normal(part) = part else {
            return None;
        };
        let name = CString::new(part.as_bytes()).ok()?;
        let flags = libc::O_DIRECTORY | libc::O_PATH;
        dir = match open(&dir, &name, flags) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), 0o700) };
                open(&dir, &name, flags).ok()?
            }
            other => other.ok()?,
        };
        let m = dir.metadata().ok()?;
        if own {
            if m.uid() != uid || m.mode() & 0o7777 != 0o700 {
                return None;
            }
        } else if (m.uid() != uid && m.uid() != 0)
            || (m.mode() & 0o022 != 0 && !(m.uid() == 0 && m.mode() & 0o1000 != 0))
        {
            return None;
        }
    }
    Some(dir)
}

pub(super) fn root() -> Option<PathBuf> {
    let absolute = |name| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    absolute("XDG_CACHE_HOME").or_else(|| absolute("HOME").map(|p| p.join(".cache")))
}

impl Entry {
    pub(super) fn new(root: &Path, fields: &[&[u8]]) -> Option<Self> {
        let dir = directory(root)?;
        let mut hash = Sha256::new();
        for field in fields {
            hash.update(field.len().to_le_bytes());
            hash.update(field);
        }
        let key = hash.finalize();
        Some(Self {
            dir,
            root: root.join("tensil/nvrtc-v1"),
            key: key.into(),
            name: CString::new(format!("{key:x}")).unwrap(),
        })
    }

    pub(super) fn path(&self) -> PathBuf {
        self.root.join(self.name.to_str().unwrap())
    }

    fn file(&self) -> io::Result<File> {
        let f = open(&self.dir, &self.name, libc::O_RDONLY)?;
        let m = f.metadata()?;
        if !m.is_file()
            || m.uid() != unsafe { libc::geteuid() }
            || m.mode() & 0o7777 != 0o600
            || m.nlink() != 1
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(f)
    }

    fn checksum(&self, bytes: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(self.key)
            .chain_update(bytes)
            .finalize()
            .into()
    }

    pub(super) fn read(&self) -> Option<CString> {
        let mut file = self.file().ok()?;
        let mut header = [0; HEADER];
        file.read_exact(&mut header).ok()?;
        let len = u64::from_le_bytes(header[32..40].try_into().unwrap());
        if header[..32] != self.key
            || !(2..=MAX_PTX as u64).contains(&len)
            || file.metadata().ok()?.len() != HEADER as u64 + len
        {
            return None;
        }
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes).ok()?;
        if file.read(&mut [0]).ok()? != 0 || header[40..] != self.checksum(&bytes) {
            return None;
        }
        CString::from_vec_with_nul(bytes).ok()
    }

    pub(super) fn publish(&self, ptx: &CStr) -> io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let bytes = ptx.to_bytes_with_nul();
        if bytes.len() > MAX_PTX {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if let Err(e) = self.file() {
            if e.kind() != io::ErrorKind::NotFound {
                return Err(e);
            }
        }
        let tmp = CString::new(format!(
            ".{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
        .unwrap();
        let mut file = open(
            &self.dir,
            &tmp,
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL,
        )?;
        let dir = self.dir.as_raw_fd();
        let result = (|| {
            file.write_all(&self.key)?;
            file.write_all(&bytes.len().to_le_bytes())?;
            file.write_all(&self.checksum(bytes))?;
            file.write_all(bytes)?;
            if unsafe { libc::renameat(dir, tmp.as_ptr(), dir, self.name.as_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        })();
        if result.is_err() {
            unsafe { libc::unlinkat(dir, tmp.as_ptr(), 0) };
        }
        result
    }
}

#[test]
fn only_reuse_intact_private_entries() {
    use std::fs;
    use std::os::unix::fs::{symlink, DirBuilderExt, PermissionsExt};

    let root = PathBuf::from(format!("/tmp/tensil-nvrtc-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
    let first = Entry::new(&root, &[b"ab", b"c"]).unwrap();
    let other = Entry::new(&root, &[b"a", b"bc"]).unwrap();
    first.publish(c"first").unwrap();
    assert_eq!(first.read().unwrap().as_c_str(), c"first");
    assert!(other.read().is_none());
    let path = first.path();
    fs::copy(&path, other.path()).unwrap();
    assert!(other.read().is_none());
    let mut bytes = fs::read(&path).unwrap();
    bytes[HEADER] ^= 1;
    fs::write(&path, &bytes).unwrap();
    assert!(first.read().is_none());
    first.publish(c"second").unwrap();
    assert_eq!(first.read().unwrap().as_c_str(), c"second");
    fs::remove_file(&path).unwrap();
    symlink(other.path(), &path).unwrap();
    assert!(first.read().is_none());
    assert!(first.publish(c"third").is_err());
    assert!(path.is_symlink());
    fs::set_permissions(&first.root, fs::Permissions::from_mode(0o770)).unwrap();
    assert!(Entry::new(&root, &[b"ab", b"c"]).is_none());
    fs::remove_dir_all(root).unwrap();
}
