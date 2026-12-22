use super::*;

pub(crate) struct Gated {
    gate: Plan,
    up: Plan,
    pair: (Arc<BatchKernel>, u32),
    #[cfg(tensil_sm75_fast)]
    g4: Option<(Arc<BatchKernel>, u32)>,
    act: (Arc<BatchKernel>, u32),
    native_act: Option<Arc<BatchKernel>>,
}

#[cfg(all(test, tensil_cubecl))]
thread_local!(pub(super) static STOCK_PAIR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

impl Gated {
    pub(crate) fn new(g: &Linear, u: &Linear) -> Result<Self> {
        const PTX: &CStr = ptx(concat!(include_str!("gated.ptx"), "\0"));
        static PAIR: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        static ACT: Mutex<Weak<BatchKernel>> = Mutex::new(Weak::new());
        #[cfg(all(test, tensil_cubecl))]
        let stock = STOCK_PAIR.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let stock = false;
        let pair = if !stock && Entry::Gated32.enabled() {
            let (source, shared) = super::pair::source()?;
            (super::nvrtc::load(&source, c"gated32")?, shared)
        } else {
            (BatchKernel::get(&PAIR, PTX, c"gated32")?, 0)
        };
        let (act, native_act) = if !stock && Entry::Actmul.enabled() {
            let source = super::pair::act_source()?;
            let native = if !select::EXPERIMENT && select::card() == Card::Gtx {
                Some(BatchKernel::get(&ACT, PTX, c"actmul")?)
            } else {
                None
            };
            (
                (
                    super::nvrtc::load(&source, c"actmul")?,
                    super::pair::ACT_THREADS,
                ),
                native,
            )
        } else {
            ((BatchKernel::get(&ACT, PTX, c"actmul")?, 256), None)
        };
        Ok(Self {
            gate: Plan::new(g, false)?,
            up: Plan::new(u, false)?,
            #[cfg(tensil_sm75_fast)]
            g4: if !stock && pair.0.context.fast()? {
                Some(dense::load(dense::Kernel::G4)?)
            } else {
                None
            },
            pair,
            act,
            native_act,
        })
    }
    pub(super) fn reserve(ws: &mut Workspace, max: usize) -> Result<()> {
        let bytes = max * 8960 * 4;
        let buffers = ws.gated.get_mut();
        if buffers.as_ref().is_none_or(|[g, _]| g.bytes < bytes) {
            *buffers = Some([Allocation::new(bytes)?, Allocation::new(bytes)?]);
        }
        if max >= 512 {
            ws.reserve_blas(1536 * (8960 + 512) * 4)?;
        }
        Ok(())
    }
    pub(super) unsafe fn enqueue(
        &self,
        ws: &Workspace,
        src: &Allocation,
        dst: &mut Allocation,
        rows: u32,
    ) -> Result<()> {
        let bytes = rows as usize * 8960 * 4;
        if rows == 0 {
            return Ok(());
        }
        if dst.bytes < bytes || src.bytes < rows as usize * 1536 * 4 {
            return Err(Error::Invalid("CUDA gated projection exceeds allocation"));
        }
        if rows == 32 {
            let (pair, threads) = (&self.pair, 256);
            #[cfg(tensil_sm75_fast)]
            let (pair, threads) = match &self.g4 {
                Some(g4)
                    if p32_gated::g4_supports(
                        rows as usize,
                        self.gate.inputs,
                        self.gate.outputs,
                        src.ptr,
                        self.gate.weights.0.ptr,
                        self.up.weights.0.ptr,
                    ) =>
                {
                    (g4, 128)
                }
                _ => (pair, threads),
            };
            let mut params = [
                &raw const src.ptr as Handle,
                &raw const self.gate.weights.0.ptr as Handle,
                &raw const self.up.weights.0.ptr as Handle,
                &raw const dst.ptr as Handle,
            ];
            return check(
                unsafe {
                    (ws.context.api.launch)(
                        pair.0.function,
                        140,
                        1,
                        1,
                        threads,
                        1,
                        1,
                        pair.1,
                        ws.stream,
                        params.as_mut_ptr(),
                        null_mut(),
                    )
                },
                "cuLaunchKernel gated32",
            );
        }
        let mut buffers = ws.gated.borrow_mut();
        let [g, u] = buffers
            .as_mut()
            .filter(|[g, _]| g.bytes >= bytes)
            .ok_or(Error::Invalid("CUDA gated scratch not reserved"))?;
        if rows == 512 {
            if let Some(b) = ws.blas_for(true)? {
                return b.gated_long(
                    ws,
                    src.ptr,
                    [self.gate.weights.0.ptr, self.up.weights.0.ptr],
                    [g.ptr, u.ptr],
                    dst.ptr,
                );
            }
        }
        unsafe {
            self.gate.enqueue(ws, src, None, g, rows as usize)?;
            self.up.enqueue(ws, src, None, u, rows as usize)?;
        }
        let count = (bytes / 16) as u32;
        let (act, threads) = match &self.native_act {
            Some(native) if rows == 512 => (native, 256),
            _ => (&self.act.0, self.act.1),
        };
        let mut params = [
            &raw const g.ptr as Handle,
            &raw const u.ptr as Handle,
            &raw const dst.ptr as Handle,
            &raw const count as Handle,
        ];
        let params = if threads == 256 {
            &mut params[..]
        } else {
            &mut params[..3]
        };
        check(
            unsafe {
                (ws.context.api.launch)(
                    act.function,
                    count.div_ceil(threads),
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    ws.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            },
            "cuLaunchKernel gated activation",
        )
    }
}
