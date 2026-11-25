use super::*;
use crate::rows::BankSpec;

const BANK_PTX: &CStr = ptx(concat!(include_str!("bank.ptx"), "\0"));
static BANK_KERNEL: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());

pub(crate) struct BankPlan {
    kernel: Arc<BatchKernel>,
    weights: Allocation,
    spec: BankSpec,
    packed: bool,
}

// SAFETY: The bank allocation is immutable after upload. Each workspace fences
// its stream before the borrow of the plan ends.
unsafe impl Sync for BankPlan {}

impl BankPlan {
    pub(crate) fn new(weights: &[Linear], spec: BankSpec) -> Result<Self> {
        let invalid = Error::Invalid("invalid CUDA indexed projection shape");
        let shape = (spec.inputs as usize, spec.outputs as usize);
        let first = weights.first().ok_or(invalid)?;
        if weights.len() != spec.experts as usize
            || weights.iter().any(|w| w.widths() != shape)
            || (spec.route_stride != 0 && spec.route_stride != spec.inputs)
            || (spec.id_stride != 0 && spec.id_stride != spec.routes)
        {
            return Err(invalid);
        }
        let packed = matches!(first.0.as_ref(), Weights::Mx(_));
        let mut bytes = 0usize;
        for weight in weights {
            let len = match weight.0.as_ref() {
                Weights::Dense { data, .. } if !packed => size_of_val(data.as_slice()),
                Weights::Mx(w) if packed => {
                    if !w.0.scales.iter().all(|s| (2..=252).contains(s)) {
                        return Err(Error::Unsupported("CUDA requires MXFP4 scales in 2..=252"));
                    }
                    w.0.codes.len() + w.0.scales.len()
                }
                _ => {
                    return Err(Error::Unsupported(
                        "CUDA indexed projection requires a homogeneous FP32 or MXFP4 bank",
                    ));
                }
            };
            bytes = bytes.checked_add(len).ok_or(invalid)?;
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(bytes)
            .map_err(|_| Error::Device("CUDA indexed projection host staging allocation"))?;
        for weight in weights {
            match weight.0.as_ref() {
                Weights::Dense { data, .. } => {
                    let data = data.as_slice();
                    // SAFETY: All bytes of the contiguous FP32 slice are initialized.
                    payload.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data))
                    });
                }
                Weights::Mx(w) => {
                    payload.extend_from_slice(&w.0.codes);
                    payload.extend_from_slice(&w.0.scales);
                }
                _ => unreachable!(),
            }
        }
        let kernel = BatchKernel::get(&BANK_KERNEL, BANK_PTX, c"indexed_projection")?;
        let weights = Allocation::new(payload.len())?;
        weights.upload(&payload)?;
        Ok(Self {
            kernel,
            weights,
            spec,
            packed,
        })
    }

    // Requires the workspace context current and a fence before releasing device borrows.
    pub(super) unsafe fn enqueue<'a>(
        &self,
        ws: &Workspace,
        input: &Allocation,
        output: &mut Allocation,
        rows: u32,
        resolve: impl Fn(u32) -> Option<&'a Allocation>,
        status: DevPtr,
    ) -> Result<()> {
        let spec = self.spec;
        let shape = Error::Invalid("unsupported CUDA indexed projection shape");
        let vectors = rows.checked_mul(spec.routes).ok_or(shape)?;
        let mut count = vectors.checked_mul(spec.outputs).ok_or(shape)?;
        if count == 0 {
            return Ok(());
        }
        if spec.checked != 0 && status == 0 {
            return Err(Error::Invalid("CUDA index status not reserved"));
        }
        let ids = resolve(spec.ids).ok_or(Error::Invalid("missing CUDA indexed projection IDs"))?;
        let input_vectors = if spec.route_stride == 0 {
            rows
        } else {
            vectors
        };
        let id_count = if spec.id_stride == 0 {
            spec.routes
        } else {
            vectors
        };
        for (a, needed) in [
            (input, u64::from(input_vectors) * u64::from(spec.inputs)),
            (&*output, u64::from(count)),
            (ids, u64::from(id_count)),
        ] {
            if needed > (a.bytes / 4) as u64 {
                return Err(Error::Invalid("CUDA indexed projection exceeds allocation"));
            }
        }
        let mut pointers = [self.weights.ptr, input.ptr, output.ptr, ids.ptr, status];
        let [weights, x, y, ids, status] = pointers.each_mut().map(|v| ptr::from_mut(v).cast());
        let mut spec = spec;
        let mut packed = u32::from(self.packed);
        let mut params = [
            weights,
            x,
            y,
            ids,
            status,
            ptr::from_mut(&mut count).cast(),
            ptr::from_mut(&mut spec).cast(),
            ptr::from_mut(&mut packed).cast(),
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
            "cuLaunchKernel indexed projection",
        )
    }
}
