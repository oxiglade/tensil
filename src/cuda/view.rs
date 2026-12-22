use super::*;
use crate::rows::RunSize;

const VIEW_PTX: &CStr = ptx(concat!(include_str!("view.ptx"), "\0"));
static VIEW_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

#[derive(Debug, PartialEq)]
enum Concat {
    Ptx,
    Generated(Option<[u32; 3]>),
}

fn concat_route(
    fixed: Option<[u32; 3]>,
    setting: impl FnOnce() -> Option<std::ffi::OsString>,
) -> Result<Concat> {
    if !cfg!(tensil_cubecl) {
        return Ok(Concat::Ptx);
    }
    #[cfg(tensil_cubecl)]
    if super::strided::stock() {
        return Ok(Concat::Ptx);
    }
    let Some(widths) = fixed else {
        #[cfg(tensil_cubecl)]
        if !select::EXPERIMENT {
            return Ok(Concat::Ptx);
        }
        return Ok(Concat::Generated(None));
    };
    match select::OPT_IN.then(setting).flatten() {
        None => {
            #[cfg(tensil_cubecl)]
            if !select::EXPERIMENT {
                return Ok(if Entry::Concat.enabled() {
                    Concat::Generated(Some(widths))
                } else {
                    Concat::Ptx
                });
            }
            Ok(Concat::Generated(None))
        }
        Some(s) if s == "generic" => Ok(Concat::Generated(None)),
        Some(s) if s == "fixed" => Ok(Concat::Generated(Some(widths))),
        _ => Err(Error::Unsupported(
            "TENSIL_CUDA_CONCAT: expected generic or fixed",
        )),
    }
}

#[test]
fn concat_selection() -> Result<()> {
    for widths in [[1024, 768, 64], [3001, 7, 1021]] {
        for value in [
            None,
            Some("generic"),
            Some("fixed"),
            Some(""),
            Some("invalid"),
        ] {
            let setting = || value.map(Into::into);
            let fixed = Some(widths);
            if cfg!(tensil_cubecl) {
                assert_eq!(concat_route(None, setting)?, Concat::Generated(None));
                let expected = match value {
                    None | Some("generic") => Ok(Concat::Generated(None)),
                    Some("fixed") => Ok(Concat::Generated(Some(widths))),
                    _ => Err(Error::Unsupported(
                        "TENSIL_CUDA_CONCAT: expected generic or fixed",
                    )),
                };
                assert_eq!(concat_route(fixed, setting), expected);
            }
            #[cfg(tensil_cubecl)]
            super::strided::STOCK_STRIDED.set(true);
            assert_eq!(concat_route(fixed, setting)?, Concat::Ptx);
            assert_eq!(concat_route(None, setting)?, Concat::Ptx);
            #[cfg(tensil_cubecl)]
            super::strided::STOCK_STRIDED.set(false);
        }
    }
    Ok(())
}

impl BatchStep {
    pub(crate) fn relative_bias() -> Result<Self> {
        #[cfg(tensil_cubecl)]
        if select::OPT_IN {
            static KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
            return Ok(Self::RelativeBias(BatchKernel::get_or_load(
                &KERNEL,
                || nvrtc::load(crate::relative_bias::source()?, c"gather_relative_bias"),
            )?));
        }
        Err(Error::Unsupported(
            "CUDA relative bias gather needs the cubecl feature",
        ))
    }

    pub(crate) fn concat(bytes: u32, sides: [u32; 2], fixed: Option<[u32; 3]>) -> Result<Self> {
        static KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        let route = concat_route(fixed, || std::env::var_os("TENSIL_CUDA_CONCAT"))?;
        #[cfg(tensil_cubecl)]
        if let Concat::Generated(widths) = route {
            return Ok(Self::Concat(
                super::strided::concat_kernel(bytes, widths)?,
                bytes,
                sides,
            ));
        }
        debug_assert_eq!(route, Concat::Ptx);
        let kernel = BatchKernel::get(&KERNEL, VIEW_PTX, c"concat_rows")?;
        #[cfg(all(test, tensil_cubecl))]
        super::strided::expect_concat(&kernel, "ptx");
        Ok(Self::Concat(kernel, bytes, sides))
    }
}

pub(crate) struct ViewPlan {
    kernel: Arc<BatchKernel>,
    element_bytes: u32,
}

impl ViewPlan {
    pub(crate) fn new(element_bytes: u32) -> Result<Self> {
        if !matches!(element_bytes, 1 | 2 | 4) {
            return Err(Error::Invalid("invalid CUDA view element size"));
        }
        #[cfg(tensil_cubecl)]
        if !super::strided::stock() && Entry::View.enabled() {
            return Ok(Self {
                kernel: super::strided::view_kernel()?,
                element_bytes,
            });
        }
        Ok(Self {
            kernel: BatchKernel::get(&VIEW_KERNEL, VIEW_PTX, c"view_copy")?,
            element_bytes,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        size: &RunSize,
    ) -> Result<()> {
        let invalid = Error::Invalid("invalid CUDA view shape");
        let shape = size.shape.get(..size.rank as usize).ok_or(invalid)?;
        if size.rows == 0 {
            return Ok(());
        }
        let mut count = 1u32;
        let mut last = u64::from(size.width);
        for (&n, &stride) in shape.iter().zip(&size.strides) {
            count = count.checked_mul(n).filter(|&v| v != 0).ok_or(invalid)?;
            last += u64::from(n - 1) * u64::from(stride);
        }
        if count != size.rows {
            return Err(invalid);
        }
        let bytes = self.element_bytes as usize;
        if last >= (input.bytes / bytes) as u64 || count as usize > output.bytes / bytes {
            return Err(Error::Invalid("CUDA view exceeds allocation"));
        }
        let mut pointers = [
            input.ptr + u64::from(size.width) * u64::from(self.element_bytes),
            output.ptr,
        ];
        let [x, y] = pointers.each_mut().map(|p| ptr::from_mut(p).cast());
        let mut params = [
            x,
            y,
            ptr::from_ref(size).cast_mut().cast(),
            ptr::from_ref(&self.element_bytes).cast_mut().cast(),
        ];
        check(
            unsafe {
                (ws.context.api.launch)(
                    self.kernel.function,
                    count.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel view",
        )
    }
}
