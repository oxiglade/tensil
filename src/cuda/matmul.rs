use super::*;
use crate::rows::RunSize;

const MATMUL_PTX: &CStr = ptx(concat!(include_str!("matmul.ptx"), "\0"));
static MATMUL_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

pub(crate) struct MatmulPlan {
    pub(super) allow_blas: bool,
    kernel: Arc<BatchKernel>,
    native: Option<Arc<BatchKernel>>,
    #[cfg(tensil_sm75_fast)]
    score: Option<(Arc<BatchKernel>, u32)>,
}

#[cfg(tensil_sm75_fast)]
fn scores(s: &RunSize) -> bool {
    s.rank == 4
        && s.shape[..3] == [2, 6, 1]
        && s.shape[3] != 0
        && s.width == 128
        && s.strides[..4] == [768, 128, 1536, 1]
        && s.rhs_strides[..4] == [128, 0, 1, 256]
}

fn p512(s: &RunSize) -> bool {
    s.rank == 4
        && s.shape[..3] == [2, 6, 512]
        && matches!(
            (s.shape[3], s.width, &s.strides[..4], &s.rhs_strides[..4]),
            (512, 128, [768, 128, 1536, 1], [128, 0, 1, 256])
                | (128, 512, [1572864, 262144, 512, 1], [128, 0, 256, 1])
        )
}

impl MatmulPlan {
    pub(crate) fn new(allow_blas: bool) -> Result<Self> {
        let stock = || BatchKernel::get(&MATMUL_KERNEL, MATMUL_PTX, c"matmul");
        let (kernel, native) = if !strided::stock() && Entry::Matmul.enabled() {
            let native = if !select::EXPERIMENT && select::card() == Card::Gtx {
                Some(stock()?)
            } else {
                None
            };
            (strided::matmul_kernel()?, native)
        } else {
            (stock()?, None)
        };
        Ok(Self {
            allow_blas,
            native,
            #[cfg(tensil_sm75_fast)]
            score: if !strided::stock() && kernel.context.fast()? {
                Some(dense::load(dense::Kernel::Score128)?)
            } else {
                None
            },
            kernel,
        })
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
        let attention = rank == 4 && shape[2] == 512;
        if self.allow_blas && attention {
            if let Some(b) = ws.blas_for(p512(size))? {
                if b.attention(lhs.ptr, rhs_ptr, output.ptr, size)? {
                    return Ok(());
                }
            }
        }
        let kernel = match &self.native {
            Some(native) if attention => native,
            _ => &self.kernel,
        };
        let launch = (kernel.function, count.div_ceil(128), 0);
        #[cfg(tensil_sm75_fast)]
        let launch = match &self.score {
            Some((kernel, shared)) if scores(size) => {
                (kernel.function, size.shape[3].div_ceil(32) * 6, *shared)
            }
            _ => launch,
        };
        let mut buffers = [lhs.ptr, rhs_ptr, output.ptr];
        let [lhs, rhs, output] = buffers.each_mut().map(|p| ptr::from_mut(p).cast());
        let mut params = [lhs, rhs, output, ptr::from_ref(size).cast_mut().cast()];
        check(
            unsafe {
                (ws.context.api.launch)(
                    launch.0,
                    launch.1,
                    1,
                    1,
                    128,
                    1,
                    1,
                    launch.2,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel matmul",
        )
    }
}

#[cfg(all(test, tensil_sm75_fast))]
#[test]
fn attention_layouts() {
    let mut s = RunSize {
        rank: 4,
        width: 128,
        ..Default::default()
    };
    s.strides[..4].copy_from_slice(&[768, 128, 1536, 1]);
    s.rhs_strides[..4].copy_from_slice(&[128, 0, 1, 256]);
    for n in [0, 1, 31, 32, 33, 513] {
        s.shape[..4].copy_from_slice(&[2, 6, 1, n]);
        assert_eq!(scores(&s), n != 0);
        assert!(!p512(&s));
    }
    for rank in [3, 5] {
        assert!(!scores(&RunSize { rank, ..s }));
    }
    assert!(!scores(&RunSize { width: 127, ..s }));
    for i in 0..3 {
        let mut bad = s;
        bad.shape[i] += 1;
        assert!(!scores(&bad));
    }
    for i in 0..4 {
        let mut bad = s;
        bad.strides[i] += 1;
        assert!(!scores(&bad));
        bad = s;
        bad.rhs_strides[i] += 1;
        assert!(!scores(&bad));
    }
    s.shape[2..4].copy_from_slice(&[512, 512]);
    assert!(p512(&s));
    s.width = 512;
    s.shape[3] = 128;
    assert!(!p512(&s));
    s.strides[..4].copy_from_slice(&[1572864, 262144, 512, 1]);
    s.rhs_strides[..4].copy_from_slice(&[128, 0, 256, 1]);
    assert!(p512(&s));
}
