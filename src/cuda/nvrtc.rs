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
    compiler: &Compiler,
    source: &CStr,
    entry: &CStr,
) -> Option<(&'static images::Images, cache::Entry)> {
    let root = cache::root()?;
    let (major, minor) = compiler.version;
    if (major, minor) != (12, 9) {
        return None;
    }
    let images = images::Images::resolve(compiler.compile as usize)?;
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

struct Compiler {
    version: (i32, i32),
    qualified: Result<()>,
    create: unsafe extern "C" fn(
        *mut Handle,
        *const c_char,
        *const c_char,
        i32,
        *const *const c_char,
        *const *const c_char,
    ) -> Status,
    compile: unsafe extern "C" fn(Handle, i32, *const *const c_char) -> Status,
    size: unsafe extern "C" fn(Handle, *mut usize) -> Status,
    get: unsafe extern "C" fn(Handle, *mut c_char) -> Status,
    destroy: unsafe extern "C" fn(*mut Handle) -> Status,
    log_size: unsafe extern "C" fn(Handle, *mut usize) -> Status,
    get_log: unsafe extern "C" fn(Handle, *mut c_char) -> Status,
}

static COMPILER: OnceLock<Result<Compiler>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaCompilerStatus {
    OpenFailed(Error),
    Unqualified(Error),
    Qualified,
}

pub(super) fn latched_compiler() -> Option<CudaCompilerStatus> {
    Some(match COMPILER.get()? {
        Err(e) => CudaCompilerStatus::OpenFailed(*e),
        Ok(c) => match c.qualified {
            Err(e) => CudaCompilerStatus::Unqualified(e),
            Ok(()) => CudaCompilerStatus::Qualified,
        },
    })
}

fn compiler() -> Result<&'static Compiler> {
    COMPILER.get_or_init(open).as_ref().map_err(|&e| e)
}

/// Checks and retains the CUDA compiler once per process, without opening a device.
/// `Err(Error::Unsupported(reason))` means plain CUDA uses hand-written kernels,
/// not that CUDA is unavailable. `Ok(())` does not say which kernels a plan uses.
pub fn cuda_compiler_status() -> Result<()> {
    compiler()?.qualified
}

fn open() -> Result<Compiler> {
    let lib = [c"libnvrtc.so.12", c"libnvrtc.so"]
        .into_iter()
        .map(|name| unsafe { dlopen(name.as_ptr(), 2) })
        .find(|lib| !lib.is_null())
        .ok_or(Error::Unsupported(
            "cannot load libnvrtc.so.12 or libnvrtc.so",
        ))?;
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
    let version = symbol!("nvrtcVersion"(*mut i32, *mut i32));
    let (mut major, mut minor) = (0, 0);
    let status = unsafe { version(&mut major, &mut minor) };
    let qualified = (|| {
        let count = symbol!("nvrtcGetNumSupportedArchs"(*mut i32));
        let archs = symbol!("nvrtcGetSupportedArchs"(*mut i32));
        if status != 0 || (major, minor) != (12, 9) {
            return Err(Error::Unsupported("expected NVRTC 12.9"));
        }
        let mut n = 0;
        if unsafe { count(&mut n) } != 0 || n <= 0 {
            return Err(Error::Unsupported("nvrtcGetNumSupportedArchs failed"));
        }
        let mut supported = vec![0; n as usize];
        if unsafe { archs(supported.as_mut_ptr()) } != 0 || !supported.contains(&61) {
            return Err(Error::Unsupported("NVRTC does not support compute_61"));
        }
        let images = images::Images::resolve(compile as usize).ok_or(Error::Unsupported(
            "cannot identify NVRTC and its sibling builtins",
        ))?;
        if images.compiler != *b"\x31\xf5\x0d\x4d\x7c\x1c\x47\x5a\x14\xb8\x16\x72\x37\xb9\x69\xac\x50\x27\x1f\xe5"
            || images.builtins != *b"\x48\x9a\x74\x15\x4c\xbb\x08\x3c\x90\x42\x77\xd0\x37\x2b\xf2\xe0\xd6\x4e\xa2\x2e"
        {
            return Err(Error::Unsupported("unqualified NVRTC or builtins build ID"));
        }
        Ok(())
    })();
    Ok(Compiler {
        qualified,
        version: (major, minor),
        create,
        compile,
        size,
        get,
        destroy,
        log_size,
        get_log,
    })
}

pub(super) fn diagnostic<'a>(entry: &'a CStr, stage: &'a str) -> impl FnOnce(&Error) + 'a {
    move |err| {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "NVRTC {entry:?} {stage}: {err}");
    }
}

pub(super) fn load(source: &CStr, entry: &CStr) -> Result<Arc<BatchKernel>> {
    RECEIPT.lock().unwrap().calls += 1;
    let compiler = compiler().inspect_err(diagnostic(entry, "preflight"))?;
    let pins = include_str!("nvrtc/qualified.sha256");
    let name = entry.to_str().unwrap();
    let checked = !select::EXPERIMENT
        && (!select::OPT_IN
            || pins
                .lines()
                .any(|line| line.split_once(' ').unwrap().0 == name));
    if checked {
        compiler
            .qualified
            .inspect_err(diagnostic(entry, "preflight"))?;
    }
    let install = |ptx: &CStr| {
        if checked {
            let pin = format!(
                "{name} {:x} {:x}",
                Sha256::digest(source.to_bytes()),
                Sha256::digest(ptx.to_bytes())
            );
            if !pins.lines().any(|line| line == pin) {
                return Err(Error::Device("unexpected CUDA source or PTX digest"));
            }
        }
        BatchKernel::load(ptx, entry)
    };
    compile_kernel(compiler, source, entry, install).inspect_err(diagnostic(entry, "prepare"))
}

fn compile_kernel(
    compiler: &Compiler,
    source: &CStr,
    entry: &CStr,
    install: impl Fn(&CStr) -> Result<Arc<BatchKernel>>,
) -> Result<Arc<BatchKernel>> {
    let Compiler {
        create,
        compile,
        size,
        get,
        destroy,
        log_size,
        get_log,
        ..
    } = compiler;
    let cache = lookup(compiler, source, entry);
    if let Some((images, file)) = &cache {
        if let Some(ptx) = file.read().filter(|_| images.unique()) {
            let kernel = install(&ptx).inspect_err(|err| {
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
    let kernel = install(&ptx)?;
    let published =
        cache.is_some_and(|(images, file)| images.unique() && file.publish(&ptx).is_ok());
    installed(entry, if published { "compiled" } else { "bypass" }, &ptx);
    Ok(kernel)
}
