use super::*;
use crate::rows::RunSize;

const MATMUL_PTX: &CStr = ptx(concat!(include_str!("matmul.ptx"), "\0"));
static MATMUL_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

pub(crate) struct MatmulPlan {
    pub(super) allow_blas: bool,
    kernel: Arc<BatchKernel>,
}

impl MatmulPlan {
    pub(crate) fn new(allow_blas: bool) -> Result<Self> {
        Ok(Self {
            allow_blas,
            kernel: Self::kernel()?,
        })
    }

    fn kernel() -> Result<Arc<BatchKernel>> {
        #[cfg(tensil_cubecl)]
        if !super::strided::stock() {
            return super::strided::matmul_kernel();
        }
        BatchKernel::get(&MATMUL_KERNEL, MATMUL_PTX, c"matmul")
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        lhs: &Allocation,
        rhs: &Allocation,
        output: &mut Allocation,
        size: &RunSize,
        rhs_offset: u32,
    ) -> Result<()> {
        let count = size.rows;
        if count == 0 {
            return Ok(());
        }
        let invalid = Error::Invalid("invalid CUDA matmul shape");
        let rank = size.rank as usize;
        let shape = size.shape.get(..rank).ok_or(invalid)?;
        if rank < 2 || shape.iter().copied().try_fold(1u32, u32::checked_mul) != Some(count) {
            return Err(invalid);
        }
        let capacity = Error::Invalid("CUDA matmul exceeds allocation");
        if count as usize > output.bytes / size_of::<f32>() {
            return Err(capacity);
        }
        if size.width != 0 {
            for (buffer, strides, contracted, offset) in [
                (lhs, &size.strides, rank - 1, 0),
                (rhs, &size.rhs_strides, rank - 2, rhs_offset),
            ] {
                let mut last = u64::from(offset);
                for (axis, (&n, &stride)) in shape.iter().zip(strides).enumerate() {
                    let extent = if axis == contracted { size.width } else { n };
                    last = last
                        .checked_add(u64::from(extent - 1) * u64::from(stride))
                        .ok_or(capacity)?;
                }
                if last >= (buffer.bytes / size_of::<f32>()) as u64 {
                    return Err(capacity);
                }
            }
        }
        let rhs_ptr = rhs.ptr + u64::from(rhs_offset) * size_of::<f32>() as u64;
        if self.allow_blas && rank == 4 && shape[2] == 512 {
            if let Some(b) = ws.blas() {
                if b.attention(lhs.ptr, rhs_ptr, output.ptr, size)? {
                    return Ok(());
                }
            }
        }
        let mut buffers = [lhs.ptr, rhs_ptr, output.ptr];
        let [lhs, rhs, output] = buffers.each_mut().map(|p| ptr::from_mut(p).cast());
        let mut params = [lhs, rhs, output, ptr::from_ref(size).cast_mut().cast()];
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
            "cuLaunchKernel matmul",
        )
    }
}
