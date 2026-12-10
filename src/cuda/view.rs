use super::*;
use crate::rows::RunSize;

const VIEW_PTX: &CStr = ptx(concat!(include_str!("view.ptx"), "\0"));
static VIEW_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

impl BatchStep {
    pub(crate) fn relative_bias() -> Result<Self> {
        #[cfg(tensil_cubecl)]
        {
            static KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
            Ok(Self::RelativeBias(BatchKernel::get_or_load(
                &KERNEL,
                || nvrtc::load(crate::relative_bias::source()?, c"gather_relative_bias"),
            )?))
        }
        #[cfg(not(tensil_cubecl))]
        Err(Error::Unsupported(
            "CUDA relative bias gather needs the cubecl feature",
        ))
    }

    pub(crate) fn concat(bytes: u32, sides: [u32; 2]) -> Result<Self> {
        static KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        #[cfg(tensil_cubecl)]
        if !super::strided::stock() {
            return Ok(Self::Concat(super::strided::concat_kernel()?, bytes, sides));
        }
        Ok(Self::Concat(
            BatchKernel::get(&KERNEL, VIEW_PTX, c"concat_rows")?,
            bytes,
            sides,
        ))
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
        if !super::strided::stock() {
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
