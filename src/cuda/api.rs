use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr::null_mut;

const fn ptx(s: &'static str) -> &'static CStr {
    match CStr::from_bytes_with_nul(s.as_bytes()) {
        Ok(s) => s,
        Err(_) => panic!("invalid embedded PTX string"),
    }
}

const DENSE_PTX: &CStr = ptx(concat!(include_str!("dense.ptx"), "\0"));
type Handle = *mut c_void;
type Status = c_int;
type DevPtr = u64;
type Device = c_int;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> Handle;
    fn dlsym(handle: Handle, name: *const c_char) -> Handle;
}

macro_rules! cuda_api {
    ($($name:ident = $symbol:literal ($($arg:ty),*);)*) => {
        driver_api! {
            init = "cuInit"(c_uint);
            device_get = "cuDeviceGet"(*mut Device, c_int);
            attribute = "cuDeviceGetAttribute"(*mut c_int,c_int,Device);
            retain = "cuDevicePrimaryCtxRetain"(*mut Handle, Device);
            release = "cuDevicePrimaryCtxRelease_v2"(Device);
            push = "cuCtxPushCurrent_v2"(Handle);
            pop = "cuCtxPopCurrent_v2"(*mut Handle);
            stream_create = "cuStreamCreate"(*mut Handle, c_uint);
            stream_destroy = "cuStreamDestroy_v2"(Handle);
            synchronize = "cuStreamSynchronize"(Handle);
            module_load = "cuModuleLoadData"(*mut Handle, *const c_void);
            module_unload = "cuModuleUnload"(Handle);
            get_function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
            alloc = "cuMemAlloc_v2"(*mut DevPtr, usize);
            alloc_host = "cuMemAllocHost_v2"(*mut Handle, usize);
            free = "cuMemFree_v2"(DevPtr);
            free_host = "cuMemFreeHost"(Handle);
            launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut Handle, *mut Handle);
            $($name = $symbol ($($arg),*);)*
        }
    };
}

macro_rules! driver_api {
    ($($name:ident = $symbol:literal ($($arg:ty),*);)*) => {
        struct Api {
            $($name: unsafe extern "C" fn($($arg),*) -> Status,)*
        }

        impl Api {
            fn open() -> Result<&'static Self> {
                static API: std::sync::OnceLock<Result<Api>> = std::sync::OnceLock::new();
                API.get_or_init(Self::load).as_ref().map_err(|&e| e)
            }

            fn library() -> Result<Handle> {
                // Keep libcuda mapped for the process lifetime, including its driver callbacks.
                static LIB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let handle = *LIB.get_or_init(|| unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) as usize }) as Handle;
                if handle.is_null() {
                    return Err(Error::Unsupported("could not load libcuda.so.1"));
                }
                Ok(handle)
            }

            fn load() -> Result<Self> {
                let handle = Self::library()?;
                $(let $name = unsafe { dlsym(handle, concat!($symbol, "\0").as_ptr().cast()) };
                  if $name.is_null() {
                      return Err(Error::Unsupported(concat!("missing CUDA driver entry point ", $symbol)));
                  }
                  let $name = unsafe {
                      std::mem::transmute::<Handle, unsafe extern "C" fn($($arg),*) -> Status>($name)
                  };)*
                let api = Self { $($name,)* };
                check(unsafe { (api.init)(0) }, "cuInit")?;
                Ok(api)
            }
        }
    };
}

fn check(status: Status, operation: &'static str) -> Result<()> {
    match status {
        0 => Ok(()),
        34 | 35 | 100 | 101 | 803 => Err(Error::Unsupported("no usable CUDA device or driver")),
        209 | 221 | 222 => Err(Error::Unsupported(
            "CUDA driver cannot load PTX for this device",
        )),
        _ => Err(Error::Device(operation)),
    }
}

fn require(status: Status, operation: &str) {
    if status != 0 {
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!("CUDA: {operation} failed with status {status}; aborting\n"),
        );
        std::process::abort();
    }
}

struct Current {
    context: Handle,
    pop: unsafe extern "C" fn(*mut Handle) -> Status,
}

impl Current {
    fn push(api: &Api, context: Handle) -> Result<Self> {
        check(unsafe { (api.push)(context) }, "cuCtxPushCurrent")?;
        Ok(Self {
            context,
            pop: api.pop,
        })
    }
}

impl Drop for Current {
    fn drop(&mut self) {
        let mut popped = null_mut();
        require(unsafe { (self.pop)(&mut popped) }, "cuCtxPopCurrent");
        if popped != self.context {
            std::process::abort();
        }
    }
}

impl Api {
    unsafe fn launch_projection(
        &self,
        stream: Handle,
        (kernel, shared): (Handle, u32),
        grid: u32,
        threads: u32,
        mut buffers: [DevPtr; 4],
        mut shape: [u32; 4],
    ) -> Status {
        let [w, x, r, y] = &mut buffers;
        let [inputs, outputs, active, flags] = &mut shape;
        let mut params = [
            (w as *mut DevPtr).cast(),
            (x as *mut DevPtr).cast(),
            (r as *mut DevPtr).cast(),
            (y as *mut DevPtr).cast(),
            (inputs as *mut u32).cast(),
            (outputs as *mut u32).cast(),
            (active as *mut u32).cast(),
            (flags as *mut u32).cast(),
        ];
        unsafe {
            (self.launch)(
                kernel,
                grid,
                1,
                1,
                threads,
                1,
                1,
                shared,
                stream,
                params.as_mut_ptr(),
                null_mut(),
            )
        }
    }
}
