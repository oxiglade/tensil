use super::*;
use std::{ffi::CString, ptr::null, sync::OnceLock};

pub(super) fn load(source: &CStr, entry: &CStr) -> Result<Arc<BatchKernel>> {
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
        let opts = [
            c"--gpu-architecture=compute_61".as_ptr(),
            c"--fmad=false".as_ptr(),
        ];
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
    BatchKernel::load(&result?, entry)
}
