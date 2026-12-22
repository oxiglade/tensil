use std::ffi::{CStr, CString, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};

const BUILTINS: &str = "libnvrtc-builtins.so.12.9";
static DISABLED: AtomicBool = AtomicBool::new(false);

#[derive(PartialEq)]
pub(super) struct Images {
    compile: usize,
    pub compiler: Vec<u8>,
    pub builtins: Vec<u8>,
}

struct Scan {
    compile: usize,
    compiler: Option<(PathBuf, Vec<u8>)>,
    builtins: Option<(PathBuf, Vec<u8>)>,
}

fn build_id(mut notes: &[u8]) -> Option<&[u8]> {
    while notes.len() >= 12 {
        let word = |i| u32::from_ne_bytes(notes[i..i + 4].try_into().unwrap()) as usize;
        let (name, size, kind) = (word(0), word(4), word(8));
        let start = 12 + name.next_multiple_of(4);
        if kind == 3 && name == 4 && notes.get(12..16)? == b"GNU\0" && size != 0 {
            return notes.get(start..start + size);
        }
        notes = notes.get(start + size.next_multiple_of(4)..)?;
    }
    None
}

unsafe extern "C" fn visit(
    info: *mut libc::dl_phdr_info,
    _: usize,
    data: *mut libc::c_void,
) -> i32 {
    // The dynamic loader holds these images for the duration of the callback.
    let (info, scan) = unsafe { (&*info, &mut *data.cast::<Scan>()) };
    let headers = unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum.into()) };
    let contains = |addr: u64, size: u64| {
        headers.iter().any(|h| {
            h.p_type == libc::PT_LOAD
                && h.p_flags & libc::PF_R != 0
                && addr >= h.p_vaddr
                && addr.saturating_add(size) <= h.p_vaddr.saturating_add(h.p_memsz)
        })
    };
    let path = unsafe { CStr::from_ptr(info.dlpi_name) }.to_bytes();
    let name = path.rsplit(|&c| c == b'/').next().unwrap();
    // A second copy can have a different filename but the same ELF SONAME.
    let mut soname = &b""[..];
    if let Some(h) = headers.iter().find(|h| h.p_type == libc::PT_DYNAMIC) {
        if !contains(h.p_vaddr, h.p_filesz) || h.p_filesz > 65536 {
            return 1;
        }
        let base = info.dlpi_addr.wrapping_add(h.p_vaddr) as *const [u64; 2];
        let (mut strings, mut len, mut offset) = (0, 0, None);
        for i in 0..h.p_filesz as usize / 16 {
            let [tag, value] = unsafe { base.add(i).read_unaligned() };
            match tag {
                0 => break,
                5 => strings = value,
                10 => len = value,
                14 => offset = Some(value),
                _ => {}
            }
        }
        if let Some(offset) = offset {
            // glibc relocates DT_STRTAB in place except in read-only dynamic sections.
            if contains(strings, len) {
                strings = strings.wrapping_add(info.dlpi_addr);
            }
            if offset >= len || !contains(strings.wrapping_sub(info.dlpi_addr), len) {
                return 1;
            }
            let ptr = strings.wrapping_add(offset) as *const u8;
            let bytes =
                unsafe { std::slice::from_raw_parts(ptr, (len - offset).min(256) as usize) };
            soname = bytes.split(|&b| b == 0).next().unwrap();
        }
    }
    let matches = |prefix: &[u8]| name.starts_with(prefix) || soname.starts_with(prefix);
    let compiler = matches(b"libnvrtc.so");
    if !compiler && !matches(b"libnvrtc-builtins.so") {
        return 0;
    }
    let slot = if compiler {
        &mut scan.compiler
    } else {
        &mut scan.builtins
    };
    if slot.is_some()
        || (compiler && !contains((scan.compile as u64).wrapping_sub(info.dlpi_addr), 1))
    {
        return 1;
    }
    for h in headers {
        if h.p_type != libc::PT_NOTE || !contains(h.p_vaddr, h.p_filesz) || h.p_filesz > 65536 {
            continue;
        }
        let addr = info.dlpi_addr.wrapping_add(h.p_vaddr);
        let notes = unsafe { std::slice::from_raw_parts(addr as *const u8, h.p_filesz as usize) };
        if let Some(id) = build_id(notes) {
            *slot = Some((PathBuf::from(OsStr::from_bytes(path)), id.to_vec()));
            return 0;
        }
    }
    1
}

impl Scan {
    fn loaded(compile: usize) -> Option<Self> {
        let mut scan = Self {
            compile,
            compiler: None,
            builtins: None,
        };
        let status = unsafe { libc::dl_iterate_phdr(Some(visit), (&mut scan as *mut Self).cast()) };
        (status == 0).then_some(scan)
    }
}

impl Images {
    fn current(compile: usize) -> Option<Self> {
        let scan = Scan::loaded(compile)?;
        let (path, compiler) = scan.compiler?;
        let (actual, builtins) = scan.builtins?;
        (path.is_absolute() && actual == path.with_file_name(BUILTINS)).then_some(Self {
            compile,
            compiler,
            builtins,
        })
    }

    pub(super) fn resolve(compile: usize) -> Option<&'static Self> {
        static IMAGES: OnceLock<Option<Images>> = OnceLock::new();
        let images = IMAGES
            .get_or_init(|| {
                let scan = Scan::loaded(compile)?;
                let (path, _) = scan.compiler?;
                if !path.is_absolute() {
                    return None;
                }
                if scan
                    .builtins
                    .as_ref()
                    .is_some_and(|(loaded, _)| loaded != &path.with_file_name(BUILTINS))
                {
                    return None;
                }
                // NVRTC normally opens builtins only at compile time. Keep the sibling loaded on hits too.
                let sibling =
                    CString::new(path.with_file_name(BUILTINS).as_os_str().as_bytes()).ok()?;
                let handle =
                    unsafe { libc::dlopen(sibling.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if handle.is_null() {
                    return None;
                }
                // A previously loaded object under another filename can own the SONAME.
                let soname = CString::new(BUILTINS).unwrap();
                let selected =
                    unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
                if !selected.is_null() {
                    unsafe { libc::dlclose(selected) };
                }
                if handle != selected {
                    return None;
                }
                Self::current(compile)
            })
            .as_ref()?;
        (images.compile == compile && images.unique()).then_some(images)
    }

    pub(super) fn unique(&self) -> bool {
        if DISABLED.load(Ordering::Acquire) {
            return false;
        }
        if Self::current(self.compile).as_ref() != Some(self) {
            DISABLED.store(true, Ordering::Release);
            return false;
        }
        true
    }
}
