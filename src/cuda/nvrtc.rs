use super::*;
use sha2::{Digest, Sha256};
use std::{ffi::CString, ptr::null, sync::OnceLock};

mod cache;
mod images;

const OPTIONS: [&CStr; 2] = [c"--gpu-architecture=compute_61", c"--fmad=false"];

struct Receipt {
    calls: u64,
    compiles: u64,
    installed: std::collections::BTreeMap<(CString, &'static str, [u8; 32]), u64>,
}

static RECEIPT: Mutex<Receipt> = Mutex::new(Receipt {
    calls: 0,
    compiles: 0,
    installed: std::collections::BTreeMap::new(),
});

fn installed(entry: &CStr, mode: &'static str, ptx: &CStr) {
    let key = (
        entry.to_owned(),
        mode,
        Sha256::digest(ptx.to_bytes()).into(),
    );
    let mut r = RECEIPT.lock().unwrap();
    // A snapshot is incomplete if installation counts don't sum to calls.
    if r.installed.len() < 256 || r.installed.contains_key(&key) {
        *r.installed.entry(key).or_default() += 1;
    }
}

fn lookup(
    lib: Handle,
    compile: usize,
    source: &CStr,
    entry: &CStr,
) -> Option<(&'static images::Images, cache::Entry)> {
    let root = cache::root()?;
    let symbol = unsafe { dlsym(lib, c"nvrtcVersion".as_ptr()) };
    if symbol.is_null() {
        return None;
    }
    let version = unsafe {
        std::mem::transmute::<Handle, unsafe extern "C" fn(*mut i32, *mut i32) -> Status>(symbol)
    };
    let (mut major, mut minor) = (0, 0);
    if unsafe { version(&mut major, &mut minor) } != 0 || (major, minor) != (12, 9) {
        return None;
    }
    let images = images::Images::resolve(compile)?;
    let cc = Context::retain().ok()?.capability().ok()?;
    let file = cache::Entry::new(
        &root,
        &[
            b"tensil-nvrtc-v1",
            source.to_bytes(),
            entry.to_bytes(),
            &cc.0.to_le_bytes(),
            &cc.1.to_le_bytes(),
            &major.to_le_bytes(),
            &minor.to_le_bytes(),
            &images.compiler,
            &images.builtins,
            OPTIONS[0].to_bytes(),
            OPTIONS[1].to_bytes(),
        ],
    )?;
    Some((images, file))
}

pub(super) fn load(source: &CStr, entry: &CStr) -> Result<Arc<BatchKernel>> {
    RECEIPT.lock().unwrap().calls += 1;
    static LIB: OnceLock<usize> = OnceLock::new();
    let lib = *LIB.get_or_init(|| {
        [c"libnvrtc.so.12", c"libnvrtc.so"]
            .into_iter()
            .map(|name| unsafe { dlopen(name.as_ptr(), 2) as usize })
            .find(|&lib| lib != 0)
            .unwrap_or(0)
    }) as Handle;
    if lib.is_null() {
        return Err(Error::Unsupported(
            "CUDA kernel compilation needs a Pascal-capable libnvrtc.so.12 or libnvrtc.so, or a build without the cubecl feature",
        ));
    }
    macro_rules! symbol {
        ($name:literal($($arg:ty),*)) => {{
            let p = unsafe { dlsym(lib, concat!($name, "\0").as_ptr().cast()) };
            if p.is_null() {
                return Err(Error::Unsupported(concat!("missing NVRTC entry point ", $name)));
            }
            unsafe { std::mem::transmute::<Handle, unsafe extern "C" fn($($arg),*) -> Status>(p) }
        }};
    }
    let create = symbol!("nvrtcCreateProgram"(*mut Handle, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char));
    let compile = symbol!("nvrtcCompileProgram"(Handle, i32, *const *const c_char));
    let size = symbol!("nvrtcGetPTXSize"(Handle, *mut usize));
    let get = symbol!("nvrtcGetPTX"(Handle, *mut c_char));
    let destroy = symbol!("nvrtcDestroyProgram"(*mut Handle));
    let log_size = symbol!("nvrtcGetProgramLogSize"(Handle, *mut usize));
    let get_log = symbol!("nvrtcGetProgramLog"(Handle, *mut c_char));
    let cache = lookup(lib, compile as usize, source, entry);
    if let Some((images, file)) = &cache {
        if let Some(ptx) = file.read().filter(|_| images.unique()) {
            let kernel = BatchKernel::load(&ptx, entry).inspect_err(|err| {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr(),
                    "NVRTC {entry:?} from {}: {err}",
                    file.path().display()
                );
            })?;
            installed(entry, "hit", &ptx);
            return Ok(kernel);
        }
    }
    let mut program = null_mut();
    if unsafe {
        create(
            &mut program,
            source.as_ptr(),
            entry.as_ptr(),
            0,
            null(),
            null(),
        )
    } != 0
    {
        return Err(Error::Device("nvrtcCreateProgram"));
    }
    let result = (|| {
        let opts = OPTIONS.map(CStr::as_ptr);
        RECEIPT.lock().unwrap().compiles += 1;
        let status = unsafe { compile(program, opts.len() as i32, opts.as_ptr()) };
        if status != 0 {
            use std::io::{stderr, Write};
            let mut len = 0;
            if unsafe { log_size(program, &mut len) } == 0 && len > 1 {
                // NVRTC only copies the complete log, never a bounded prefix.
                if len <= 8192 {
                    let mut log = vec![0; len];
                    if unsafe { get_log(program, log.as_mut_ptr().cast()) } == 0 {
                        log[len - 1] = b'\n';
                        let _ = stderr().write_all(&log);
                    }
                } else {
                    let _ = writeln!(
                        stderr(),
                        "NVRTC: omitted {len}-byte log for {entry:?} (status {status})"
                    );
                }
            }
            return Err(match status {
                5 => Error::Unsupported("NVRTC does not accept compute_61 for Pascal"),
                7 => Error::Unsupported("NVRTC needs its matching libnvrtc-builtins"),
                _ => Error::Device("nvrtcCompileProgram"),
            });
        }
        let mut len = 0;
        if unsafe { size(program, &mut len) } != 0 || len == 0 {
            return Err(Error::Device("nvrtcGetPTXSize"));
        }
        let mut ptx = vec![0; len];
        if unsafe { get(program, ptx.as_mut_ptr().cast()) } != 0 {
            return Err(Error::Device("nvrtcGetPTX"));
        }
        CString::from_vec_with_nul(ptx).map_err(|_| Error::Device("invalid NVRTC PTX"))
    })();
    if unsafe { destroy(&mut program) } != 0 {
        return Err(Error::Device("nvrtcDestroyProgram"));
    }
    let ptx = result?;
    let kernel = BatchKernel::load(&ptx, entry)?;
    let published =
        cache.is_some_and(|(images, file)| images.unique() && file.publish(&ptx).is_ok());
    installed(entry, if published { "compiled" } else { "bypass" }, &ptx);
    Ok(kernel)
}
