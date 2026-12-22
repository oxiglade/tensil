use super::{Element, Error, Linear, Result, Weights};
use std::{
    ffi::c_void,
    ptr::NonNull,
    slice,
    sync::{Arc, Mutex, OnceLock},
};
mod argsort;
mod attn_f32;
mod bank;
mod conv;
mod copy;
mod decode;
mod dense;
mod embed;
#[cfg(all(test, not(tensil_cubecl)))]
#[path = "expand_race.rs"]
mod expand_race;
#[cfg(tensil_cubecl)]
mod flash;
mod fp;
#[cfg(tensil_cubecl)]
mod fp16x2;
mod gate;
#[cfg(tensil_cubecl)]
mod gemm;
mod gemv;
#[cfg(all(test, not(tensil_cubecl)))]
#[path = "gemv_race.rs"]
mod gemv_race;
mod index;
mod mlp;
#[cfg(tensil_cubecl)]
mod mpp;
mod mx;
mod norm;
mod normalize;
mod pending;
mod point;
#[cfg(all(test, not(tensil_cubecl)))]
#[path = "point_race.rs"]
mod point_race;
mod prefill;
#[cfg(tensil_cubecl)]
mod project;
mod qkv;
#[cfg(all(test, not(tensil_cubecl)))]
#[path = "qkv_race.rs"]
mod qkv_race;
mod reduce;
mod scan;
mod strided;
mod tile;
mod unique;
mod view;
#[cfg(tensil_cubecl)]
mod window;
use pending::Pending;
pub(crate) use pending::Usage;

unsafe extern "C" {
    fn tensil_metal_buffer(bytes: usize, contents: *mut *mut c_void) -> *mut c_void;
    fn tensil_metal_drop_buffer(buffer: *mut c_void);
    fn tensil_metal_workspace_new() -> *mut c_void;
    fn tensil_metal_mlp_set(generated: *const *mut c_void) -> *const c_void;
    fn tensil_metal_reserve_mlp(workspace: *mut c_void, set: *const c_void) -> bool;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_mlp_stock() -> bool;
    fn tensil_metal_reserve_vtags(workspace: *mut c_void, generated: bool) -> bool;
    fn tensil_metal_reserve_split(workspace: *mut c_void, pipelines: *const c_void);
    #[cfg(tensil_cubecl)]
    fn tensil_metal_split_generated(sources: *const *const std::ffi::c_char) -> *const c_void;
    pub(super) safe fn tensil_metal_mlp_missing() -> bool;
    pub(super) safe fn tensil_metal_fp16x2_failed() -> bool;
    fn tensil_metal_fp16x2_site(plan: *const c_void, inputs: u32, width: u32) -> bool;
    fn tensil_metal_fp16x2_weights(plan: *const c_void, inputs: u32, width: u32) -> bool;
    fn tensil_metal_reserve_fp16x2(
        workspace: *mut c_void,
        stages: *const StageDesc,
        len: usize,
        swiglu: *const P512SwiGlu,
        swiglu_len: usize,
        strict: bool,
    );
    safe fn tensil_metal_decode_split() -> bool;
    #[cfg(tensil_cubecl)]
    safe fn tensil_metal_split_kernels() -> u32;
    fn tensil_metal_workspace_drop(workspace: *mut c_void);
    fn tensil_metal_copy_prepare(
        rank: u32,
        shape: *const u32,
        strides: *const i64,
        offset: u64,
        input_dtype: u32,
        output_dtype: u32,
        numeric: u32,
        source: *const std::ffi::c_char,
    ) -> *mut c_void;
    fn tensil_metal_copy_drop(plan: *mut c_void);
    fn tensil_metal_copy_run(
        plan: *mut c_void,
        workspace: *mut c_void,
        input: *mut c_void,
        output: *mut c_void,
        n: u32,
    ) -> bool;
    fn tensil_metal_upload_weights(
        codes: *const u8,
        bytes: usize,
        scales: *const u8,
        scale_bytes: usize,
        nv_table: *const f32,
        interleaved_rows: u32,
    ) -> *mut c_void;
    fn tensil_metal_drop_weights(weights: *mut c_void);
    fn tensil_metal_prepare(
        weights: *mut c_void,
        format: u32,
        inputs: u32,
        width: u32,
        min_rows: u32,
        max_rows: u32,
        fused: bool,
        shared: *mut c_void,
        offset: usize,
        bf16_inputs: bool,
        one_cols: *mut u32,
        gemv_miss: u32,
        gemv_failed: *mut bool,
    ) -> *mut c_void;
    safe fn tensil_metal_gemv_failed();
    fn tensil_metal_install_mx_one(plan: *mut c_void, source: *const std::ffi::c_char) -> bool;
    fn tensil_metal_apple8_only() -> bool;
    fn tensil_metal_m2() -> bool;
    safe fn tensil_metal_gpu_cores() -> u32;
    fn tensil_metal_runs_single_down(plan: *const c_void) -> bool;
    fn tensil_metal_install_dense_one(plan: *mut c_void, source: *const std::ffi::c_char) -> bool;
    fn tensil_metal_drop_plan(plan: *mut c_void);
    #[cfg(test)]
    fn tensil_metal_run(
        plan: *mut c_void,
        workspace: *mut c_void,
        x: *mut c_void,
        r: *mut c_void,
        out: *mut c_void,
        n: u32,
    ) -> bool;
    fn tensil_metal_run_stages(
        workspace: *mut c_void,
        stages: *const StageDesc,
        len: usize,
        outputs: *const NonNull<c_void>,
        outputs_len: usize,
        scratch: *const NonNull<c_void>,
        sizes: *const crate::rows::StageRun,
        args: *const NonNull<c_void>,
        args_len: usize,
        constants: *const NonNull<c_void>,
        constants_len: usize,
        index_error: *mut c_void,
        prefill: *const Prefill,
        prefill_len: usize,
        prefill_pipeline: *mut c_void,
        v_tags: *const c_void,
        decode_attention: *mut c_void,
        flash_f32: *mut c_void,
        attn_f32: *mut c_void,
        post_qkv: *mut c_void,
        post_qkv_p512_lanes: u32,
        rms_gain: *mut c_void,
        gate_up: *const GateUp,
        joined: *const Joined,
        joined_len: usize,
        bf16_residual: *const usize,
        bf16_residual_len: usize,
        bf16_out: *const usize,
        bf16_out_len: usize,
        bf16_in: *const usize,
        bf16_in_len: usize,
        p512_swiglu: *const P512SwiGlu,
        p512_swiglu_len: usize,
        strict_swiglu: *const c_void,
        limbs: *const c_void,
        fp16x2: bool,
        fp16x2_generated: *const c_void,
        bf16: *const Bf16Stages,
        submitted: *mut *mut c_void,
        idle: bool,
    ) -> bool;
    pub(super) safe fn tensil_metal_m5_max() -> bool;
    #[cfg(any(test, tensil_cubecl))]
    pub(super) safe fn tensil_metal_prefill_32_only() -> bool;
    pub(super) safe fn tensil_metal_fp16x2_bytes() -> usize;
    pub(super) safe fn tensil_metal_capability() -> bool;
    pub(super) safe fn tensil_metal_post_qkv_prefill() -> bool;
    pub(super) safe fn tensil_metal_fuse_residual() -> bool;
    fn tensil_metal_strict_swiglu() -> *mut c_void;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_strict_swiglu_generated(
        product: *const std::ffi::c_char,
        copy: *const std::ffi::c_char,
    ) -> *const c_void;
    pub(super) safe fn tensil_metal_post_qkv_pipeline() -> *mut c_void;
    safe fn tensil_metal_post_qkv_p512_lanes() -> u32;
    safe fn tensil_metal_rms_gain_pipeline() -> *mut c_void;
    safe fn tensil_metal_bf16_stages() -> *const Bf16Stages;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_bf16_stages_generated(
        sources: *const *const std::ffi::c_char,
    ) -> *const Bf16Stages;
    fn tensil_metal_flash_f32(source: *const std::ffi::c_char) -> *mut c_void;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_fp16x2_generated(sources: *const *const std::ffi::c_char) -> *const c_void;
    safe fn tensil_metal_post_qkv_any() -> *mut c_void;
    fn tensil_metal_route(out: *mut u8, cap: usize, reset: bool) -> usize;
    fn tensil_metal_note_fallback(entry: *const std::ffi::c_char);
    pub(super) safe fn tensil_metal_bf16_inputs_available() -> bool;
    fn tensil_metal_gate_up_pipeline() -> *mut c_void;
    fn tensil_metal_prefill_pipeline() -> *mut c_void;
    fn tensil_metal_prefill_variant() -> u32;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_prefill_generated(
        sources: *const *const std::ffi::c_char,
        len: usize,
    ) -> *mut c_void;
    fn tensil_metal_vtags_generated(
        writer: *const std::ffi::c_char,
        attention: *const std::ffi::c_char,
    ) -> *mut c_void;
    #[cfg(tensil_cubecl)]
    safe fn tensil_metal_decode_mode() -> u32;
    fn tensil_metal_decode_attention(generated: *const std::ffi::c_char) -> *mut c_void;
    fn tensil_metal_view_pipeline() -> *mut c_void;
    fn tensil_metal_concat_pipeline() -> *mut c_void;
    fn tensil_metal_matmul_pipeline() -> *mut c_void;
    fn tensil_metal_conv2d_pipeline() -> *mut c_void;
    fn tensil_metal_embedding_pipeline() -> *mut c_void;
    fn tensil_metal_append_pipeline() -> *mut c_void;
    fn tensil_metal_point_prepare(
        spec: *const crate::pointwise::PointSpec,
        source: *const std::ffi::c_char,
        generated: *mut c_void,
        binary: *mut c_void,
        counts: *const u32,
        m2: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_plan_simdgroup_gemm(plan: *const c_void) -> bool;
    #[cfg(not(tensil_cubecl))]
    fn tensil_metal_m2_tile(plan: *const c_void, min: u32, max: u32) -> u32;
    fn tensil_metal_plan_kernels(plan: *const c_void, kernels: *mut u32);
    fn tensil_metal_use_kernel(plan: *mut c_void, pipeline: *mut c_void, slot: u32) -> bool;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_bf16_gemm_generated(
        sources: *const *const std::ffi::c_char,
        copy: *mut c_void,
    ) -> *const c_void;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_f32_gemm_generated(
        sources: *const *const std::ffi::c_char,
        copy: *mut c_void,
    ) -> *const c_void;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_use_splitk(plan: *mut c_void, partial: *mut c_void, sum: *mut c_void) -> bool;
    fn tensil_metal_drop_splitk(plan: *mut c_void);
    fn tensil_metal_splitk_bytes(plan: *const c_void, rows: u32) -> usize;
    fn tensil_metal_reserve_splitk(workspace: *mut c_void, bytes: usize);
    #[cfg(tensil_cubecl)]
    fn tensil_metal_use_p32_split(
        plan: *mut c_void,
        parts: u32,
        tile: *mut c_void,
        sum: *mut c_void,
    ) -> bool;
    fn tensil_metal_p32_bytes(plan: *const c_void) -> usize;
    fn tensil_metal_use_gemm(plan: *mut c_void, gemm: *const c_void);
    fn tensil_metal_check_attn_f32(pipeline: *mut c_void) -> bool;
    fn tensil_metal_point_drop(plan: *mut c_void);
    fn tensil_metal_scan_prepare(
        width: u32,
        op: u32,
        reverse: u32,
        inclusive: u32,
        generated: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_reduce_prepare(
        width: u32,
        op: u32,
        generated: *mut c_void,
        decode: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_max_threads(pipeline: *mut c_void) -> usize;
    fn tensil_metal_argsort_prepare(
        width: u32,
        descending: u32,
        generated: *mut c_void,
        padded: u32,
    ) -> *mut c_void;
    fn tensil_metal_norm_prepare(
        width: u32,
        group_width: u32,
        kind: u32,
        eps: f32,
        generated: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_rms_kernels(plan: *const c_void) -> RmsKernels;
    fn tensil_metal_use_rms_ordered(plan: *mut c_void, pipeline: *mut c_void) -> bool;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_install_rms_ordered(
        plan: *mut c_void,
        source: *const std::ffi::c_char,
        name: *const std::ffi::c_char,
    ) -> bool;
    fn tensil_metal_use_rms_single(plan: *mut c_void, pipeline: *mut c_void) -> bool;
    fn tensil_metal_generated_pipeline(
        source: *const std::ffi::c_char,
        name: *const std::ffi::c_char,
    ) -> *mut c_void;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_generated_mpp_allowed() -> bool;
    #[cfg(tensil_cubecl)]
    fn tensil_metal_mpp_pipeline(
        source: *const std::ffi::c_char,
        name: *const std::ffi::c_char,
    ) -> *mut c_void;
    fn tensil_metal_unique_prepare(
        width: u32,
        capacity: u32,
        fill: f32,
        count: u32,
        generated: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_scan_drop(plan: *mut c_void);
    fn tensil_metal_index_prepare(
        spec: *const crate::rows::IndexSpec,
        generated: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_index_drop(plan: *mut c_void);
    fn tensil_metal_bank_prepare(
        spec: *const crate::rows::BankSpec,
        weights: *mut c_void,
        scales: *mut c_void,
        generated: *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_bank_drop(plan: *mut c_void);
    fn tensil_metal_expert_steps(
        b1: *const f32,
        b2: *const f32,
        up: *mut c_void,
        down: *mut c_void,
        rows: u32,
        generated: *const *mut c_void,
    ) -> *mut c_void;
    fn tensil_metal_drop_steps(steps: *mut c_void);
    fn tensil_metal_scratch(elements: usize) -> *mut c_void;
    fn tensil_metal_run_expert(
        up: *mut c_void,
        down: *mut c_void,
        steps: *mut c_void,
        workspace: *mut c_void,
        z: *mut c_void,
        h: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        n: u32,
    ) -> bool;
}

pub(super) struct Buffer<T = f32> {
    handle: NonNull<c_void>,
    rows: *mut T,
    cap: usize,
    pub(crate) usage: Usage,
}

// SAFETY: The handle owns its retain. Usage fences pending device access across moves.
unsafe impl<T: Element> Send for Buffer<T> {}

impl<T: Element> Buffer<T> {
    pub(super) fn new(cap: usize) -> Result<Self> {
        let mut rows = std::ptr::null_mut();
        let handle = unsafe { tensil_metal_buffer((cap * size_of::<T>()).max(1), &mut rows) };
        let handle =
            NonNull::new(handle).ok_or(Error::Device("could not allocate shared Metal buffer"))?;
        Ok(Self {
            handle,
            rows: rows.cast(),
            cap,
            usage: Usage::default(),
        })
    }
    pub(super) fn as_slice(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.rows, self.cap) }
    }
    pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.rows, self.cap) }
    }
}

pub(crate) type Binding<'a> = (NonNull<c_void>, &'a Usage, *const u8);

impl<T> Buffer<T> {
    pub(crate) fn binding(&self) -> Binding<'_> {
        (self.handle, &self.usage, self.rows.cast())
    }
    pub(super) fn handle(&self) -> NonNull<c_void> {
        self.handle
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        let _ = self.usage.host(false);
        unsafe { tensil_metal_drop_buffer(self.handle.as_ptr()) }
    }
}

pub(super) struct Workspace(NonNull<c_void>, Option<Buffer<u32>>, Arc<Mutex<Pending>>);
// SAFETY: Only the workspace submits. Other threads can drain its locked pending list, which also
// commits a command buffer left open by TENSIL_DECODE_ONE_CB; the workspace encodes into that buffer
// only under the same lock, and runs outside it start only after their caller drained the list.
unsafe impl Send for Workspace {}

impl Workspace {
    pub(super) fn new() -> Result<Self> {
        let pending: Arc<Mutex<Pending>> = Arc::default();
        // Darwin initializes the native mutex on its first lock.
        drop(pending.lock().unwrap());
        NonNull::new(unsafe { tensil_metal_workspace_new() })
            .map(|queue| Self(queue, None, pending))
            .ok_or(Error::Device("could not create Metal queue"))
    }

    pub(super) fn reserve_index_error(&mut self) -> Result<()> {
        if self.1.is_none() {
            self.1 = Some(Buffer::new(1)?);
        }
        Ok(())
    }

    pub(super) fn reserve_fusions(&mut self, batch: &Batch, v_tags: bool) -> Result<()> {
        #[cfg(test)]
        let v_tags = v_tags && !UNTAGGED.get();
        if let Some(set) = batch.limbs {
            if !unsafe { tensil_metal_reserve_mlp(self.0.as_ptr(), set.as_ptr()) } {
                return Err(Error::Device(
                    "could not reserve the generated Metal P512 limbs",
                ));
            }
        }
        if v_tags
            && batch.prefill_pipeline.is_some()
            && batch.post_qkv.is_some()
            && !unsafe { tensil_metal_reserve_vtags(self.0.as_ptr(), batch.v_tags.is_some()) }
        {
            return Err(Error::Device(
                "could not reserve the generated Metal V tags",
            ));
        }
        if batch.decode_split {
            unsafe {
                tensil_metal_reserve_split(
                    self.0.as_ptr(),
                    batch
                        .split_pipelines
                        .map_or(std::ptr::null(), |p| p.as_ptr().cast_const()),
                )
            }
        }
        if batch.splitk_bytes != 0 {
            unsafe { tensil_metal_reserve_splitk(self.0.as_ptr(), batch.splitk_bytes) }
        }
        if batch.p512_swiglu.fp16x2 {
            unsafe {
                tensil_metal_reserve_fp16x2(
                    self.0.as_ptr(),
                    batch.descriptors.as_ptr(),
                    batch.descriptors.len(),
                    batch.p512_swiglu.stages.as_ptr(),
                    batch.p512_swiglu.stages.len(),
                    batch.p512_swiglu.strict.is_some(),
                )
            }
        }
        Ok(())
    }

    pub(super) fn reserve_outputs(&self, outputs: usize) -> Result<()> {
        self.2.lock().unwrap().reserve(outputs)
    }

    pub(super) fn drain(&self) -> Result<()> {
        self.2.lock().unwrap().check(true, 0)
    }

    pub(super) fn run_guard(&self) -> Result<pending::Drain> {
        self.2.lock().unwrap().check(false, 0)?;
        Ok(pending::Drain(Some(self.2.clone())))
    }

    pub(super) fn batch_parts(
        &mut self,
        checked: bool,
    ) -> Result<(NonNull<c_void>, Option<&mut Buffer<u32>>)> {
        let error = checked
            .then(|| {
                self.1
                    .as_mut()
                    .ok_or(Error::Invalid("Metal index error word not reserved"))
            })
            .transpose()?;
        Ok((self.0, error))
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        self.2.lock().unwrap_or_else(|p| p.into_inner()).finish();
        unsafe { tensil_metal_workspace_drop(self.0.as_ptr()) }
    }
}

pub(super) struct CopyPlan(NonNull<c_void>);
// SAFETY: Runs share only the immutable layout and pipeline. Each run borrows its
// workspace and output exclusively and waits before releasing its borrows.
unsafe impl Send for CopyPlan {}
unsafe impl Sync for CopyPlan {}

impl CopyPlan {
    pub(super) fn new(
        shape: &[u32],
        strides: &[i64],
        offset: u64,
        input: u32,
        output: u32,
        numeric: u32,
    ) -> Result<Self> {
        if shape.len() != strides.len() {
            return Err(Error::Invalid("invalid Metal copy layout"));
        }
        let rank =
            u32::try_from(shape.len()).map_err(|_| Error::Invalid("Metal copy rank too large"))?;
        // Element codes past U8 go to the native check, which refuses them.
        #[cfg(all(test, tensil_cubecl))]
        let generated = !STOCK_COPY.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let generated = true;
        #[cfg(not(tensil_cubecl))]
        let generated = false;
        let source = (generated && input <= 4 && output <= 4)
            .then(|| strided::source(input, output, numeric != 0))
            .transpose()?;
        NonNull::new(unsafe {
            tensil_metal_copy_prepare(
                rank,
                shape.as_ptr(),
                strides.as_ptr(),
                offset,
                input,
                output,
                numeric,
                source.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            )
        })
        .map(Self)
        .ok_or(Error::Device("could not prepare Metal materialization"))
    }
    pub(super) fn run<T, U>(
        &self,
        ws: &mut Workspace,
        x: &Buffer<T>,
        out: &mut Buffer<U>,
        n: u32,
    ) -> Result<()> {
        if unsafe {
            tensil_metal_copy_run(
                self.0.as_ptr(),
                ws.0.as_ptr(),
                x.handle.as_ptr(),
                out.handle.as_ptr(),
                n,
            )
        } {
            Ok(())
        } else {
            Err(Error::Device("Metal materialization failed"))
        }
    }
}
impl Drop for CopyPlan {
    fn drop(&mut self) {
        unsafe { tensil_metal_copy_drop(self.0.as_ptr()) }
    }
}

pub(super) struct DeviceWeights(NonNull<c_void>);

// SAFETY: The retained Metal buffers are immutable after upload.
unsafe impl Send for DeviceWeights {}
unsafe impl Sync for DeviceWeights {}

impl DeviceWeights {
    pub(super) fn new(layer: &Linear) -> Result<Self> {
        let (format, codes, scales) = layer.encoded_parts();
        let table: [f32; 128];
        let mut nv_table = std::ptr::null();
        match &layer.0.host {
            Weights::Mx(_) if !scales.iter().all(|s| (2..=252).contains(s)) => {
                return Err(Error::Unsupported("Metal requires MXFP4 scales in 2..=252"));
            }
            Weights::Int(w) => {
                let bound = (1u32 << (w.bits - 1)) as f32;
                if !w
                    .parts()
                    .1
                    .iter()
                    .all(|&s| s.is_normal() && (s * bound).is_finite())
                {
                    return Err(Error::Unsupported(
                        "Metal requires normal finite integer weight magnitudes",
                    ));
                }
            }
            Weights::Nv(w) => {
                table = w.scale_table();
                let supported =
                    table.map(|s| s == 0. || ((0.5 * s).is_normal() && (6. * s).is_finite()));
                if !w.blocks.scales.iter().all(|&s| supported[usize::from(s)]) {
                    return Err(Error::Unsupported(
                        "Metal requires zero or normal finite NVFP4 weights",
                    ));
                }
                nv_table = table.as_ptr();
            }
            _ => (),
        };
        let len = codes.len()
            / match format {
                0 => 4,
                1 => 2,
                _ => 1,
            };
        if len > u32::MAX as usize {
            return Err(Error::Unsupported("Metal weight indices exceed 32 bits"));
        }
        NonNull::new(unsafe {
            tensil_metal_upload_weights(
                codes.as_ptr(),
                codes.len(),
                scales.as_ptr(),
                scales.len(),
                nv_table,
                if format == 4 {
                    layer.widths().1 as u32
                } else {
                    0
                },
            )
        })
        .map(Self)
        .ok_or(Error::Device("could not upload Metal weights"))
    }
}

impl Drop for DeviceWeights {
    fn drop(&mut self) {
        unsafe { tensil_metal_drop_weights(self.0.as_ptr()) }
    }
}

pub(super) struct Plan {
    handle: NonNull<c_void>,
    _weights: Option<Arc<DeviceWeights>>,
}

// SAFETY: This uniquely owns the native plan and its retained Metal resources.
// Encoders are local to each run, which waits for all committed work before returning.
unsafe impl Send for Plan {}

fn gemv_failure() -> Error {
    tensil_metal_gemv_failed();
    Error::Device("Metal decode GEMV unavailable; restart with TENSIL_DECODE_GEMV=tile and decode fusions unset to allow different rounding")
}

impl Plan {
    pub(super) fn new(
        layer: &Linear,
        rows: &std::ops::RangeInclusive<usize>,
        fused: bool,
        bf16_inputs: bool,
    ) -> Result<Self> {
        Self::with_storage(layer, rows, fused, None, bf16_inputs, true)
    }

    pub(super) fn raw_stage(
        layer: &Linear,
        rows: &std::ops::RangeInclusive<usize>,
        can_run_one: bool,
        bf16_inputs: bool,
    ) -> Result<Self> {
        Self::with_storage(layer, rows, false, None, bf16_inputs, can_run_one)
    }

    fn with_storage(
        layer: &Linear,
        rows: &std::ops::RangeInclusive<usize>,
        fused: bool,
        storage: Option<(&Buffer<u16>, usize)>,
        bf16_inputs: bool,
        can_run_one: bool,
    ) -> Result<Self> {
        #[cfg(not(tensil_cubecl))]
        let decode = m5_decode_gemv()?;
        #[cfg(not(tensil_cubecl))]
        if std::env::var_os("TENSIL_DECODE_GEMV")
            .is_some_and(|v| v == "wide4-small" || v == "wide4-mixed")
        {
            return Err(Error::Unsupported(
                "TENSIL_DECODE_GEMV=wide4-small or wide4-mixed without cubecl",
            ));
        }
        let (inputs, width) = layer.widths();
        let weights = storage
            .is_none()
            .then(|| layer.device_weights())
            .transpose()?;
        let (shared, offset) = storage.map_or((std::ptr::null_mut(), 0), |(buf, offset)| {
            (buf.handle().as_ptr(), offset)
        });
        let mut cols = 0;
        #[cfg(test)]
        let gemv_miss = GEMV_MISS.get();
        #[cfg(not(test))]
        let gemv_miss = 0;
        let mut gemv_failed = false;
        let handle = NonNull::new(unsafe {
            tensil_metal_prepare(
                weights
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |w| w.0.as_ptr()),
                layer.encoded_parts().0,
                inputs as u32,
                width as u32,
                *rows.start() as u32,
                *rows.end() as u32,
                fused,
                shared,
                offset,
                bf16_inputs,
                &mut cols,
                gemv_miss,
                &mut gemv_failed,
            )
        })
        .ok_or_else(|| {
            if gemv_failed {
                gemv_failure()
            } else {
                Error::Device("could not prepare Metal residual")
            }
        })?;
        #[cfg(all(test, not(tensil_cubecl)))]
        if !shared.is_null() && expand_race::OFFSET.get() {
            eprintln!("shared {shared:p} {offset}");
        }
        let plan = Self {
            handle,
            _weights: weights,
        };
        #[cfg(not(tensil_cubecl))]
        if decode && !bf16_inputs && rows.contains(&1) {
            let mut variants = [0u32; 13];
            unsafe { tensil_metal_plan_kernels(handle.as_ptr(), variants.as_mut_ptr()) };
            if variants[5] != 0 && variants[6] == 0 {
                static BUILT: RowPipeline = RowPipeline::new();
                if let Some(p) = optional_twin(&BUILT, c"decode_gemv", || gemv::source(0, false)) {
                    #[cfg(test)]
                    let fail = gemv_race::FAIL_INSTALL.get();
                    #[cfg(not(test))]
                    let fail = false;
                    if fail || !unsafe { tensil_metal_use_kernel(handle.as_ptr(), p.as_ptr(), 5) } {
                        unsafe { tensil_metal_note_fallback(c"decode_gemv".as_ptr()) };
                    }
                }
            }
        }
        // The one-column text has qualified only on the M2 family (Apple8); elsewhere it needs `cubecl`.
        // Without `cubecl`, a failed install keeps the stock kernel this build used before.
        if can_run_one && (generated_by_default(cols) || cfg!(tensil_cubecl) && cols != 0) {
            let source = mx::source(inputs as u32 / 32, width as u32, cols);
            let installed =
                optional_source(c"project_mx_vec", source)?.is_some_and(|source| unsafe {
                    tensil_metal_install_mx_one(handle.as_ptr(), source.as_ptr())
                });
            if !installed {
                if cfg!(tensil_cubecl) {
                    return Err(Error::Device("could not prepare one-row Metal MXFP4"));
                }
                unsafe { tensil_metal_note_fallback(c"project_mx_vec".as_ptr()) };
            }
        }
        if can_run_one
            && (cfg!(tensil_cubecl)
                || (matches!((inputs, width), (8960, 1536) | (4096, 1024)) && m2_defaults()))
            && unsafe { tensil_metal_runs_single_down(handle.as_ptr()) }
        {
            let install = dense::source(inputs as u32, width as u32).and_then(|source| {
                unsafe { tensil_metal_install_dense_one(handle.as_ptr(), source.as_ptr()) }
                    .then_some(())
                    .ok_or(Error::Device(
                        "could not prepare one-row Metal dense projection",
                    ))
            });
            if cfg!(tensil_cubecl) {
                install?;
            } else if install.is_err() {
                unsafe { tensil_metal_note_fallback(c"project_dense_vec".as_ptr()) };
            }
        }
        #[cfg(not(tensil_cubecl))]
        if !bf16_inputs && storage.is_none() && inputs == 1536 {
            let variant = unsafe {
                tensil_metal_m2_tile(handle.as_ptr(), *rows.start() as u32, *rows.end() as u32)
            };
            if let Some(pipeline) =
                qualified_row(c"project_tile", || tile::source(variant), variant != 0)?
            {
                if !unsafe { tensil_metal_use_kernel(handle.as_ptr(), pipeline.as_ptr(), 13) } {
                    unsafe { tensil_metal_note_fallback(c"project_tile".as_ptr()) };
                }
            }
        }
        // Slot 14 keeps the stock tile available for other row counts. Only the gate plan reads
        // both halves of the joined weights, starting at offset zero.
        #[cfg(not(tensil_cubecl))]
        if tensil_metal_m2_prefill() {
            let mut variants = [0u32; 13];
            unsafe { tensil_metal_plan_kernels(handle.as_ptr(), variants.as_mut_ptr()) };
            if (inputs, width) == (8960, 1536)
                && !bf16_inputs
                && rows.contains(&512)
                && variants[0] == 0x840
                && variants[2] != 0
                && std::env::var_os("TENSIL_M1_PREFILL").is_none()
            {
                variants[3] = 1;
            }
            let kh_tile = matches!((inputs, width), (1536, 1536) | (1536, 256) | (8960, 1536))
                || ((inputs, width) == (1536, 8960)
                    && matches!(storage, Some((_, 0)))
                    && !bf16_inputs);
            for slot in [0, 2, 3, 4] {
                let (entry, pipeline) = match (slot, variants[slot as usize]) {
                    (_, 0) => continue,
                    (0, 0x840) if kh_tile => (c"project_tile", bf16_tile()),
                    (0, _) => continue,
                    (2, _) => (c"mlp_k64", mlp_tile(false)),
                    (3, _) => (c"expand16", mlp_tile(true)),
                    _ => (c"gate_up_prefill", gate_up_prefill()),
                };
                #[cfg(test)]
                let pipeline =
                    if KH_INSTALL_FAIL.get() || (slot == 3 && EXPAND16_INSTALL_FAIL.get()) {
                        Ok(None)
                    } else {
                        pipeline
                    };
                let slot = if slot == 0 { 14 } else { slot };
                let installed = matches!(pipeline, Ok(Some(p))
                    if unsafe { tensil_metal_use_kernel(handle.as_ptr(), p.as_ptr(), slot) });
                if !installed {
                    unsafe { tensil_metal_note_fallback(entry.as_ptr()) };
                }
            }
        }
        // On the 40-core M5 Max, 1536 -> 1536 tiles of variant 0x840 at 512 rows, the Q and attention output
        // projections PT2 timed on st1, run the generated tile (slot 14), which gives the stock bits. A failed install
        // keeps the stock tile and counts one fallback.
        #[cfg(not(tensil_cubecl))]
        if m5_tile()? && (inputs, width) == (1536, 1536) && rows.contains(&512) {
            let mut variants = [0u32; 13];
            unsafe { tensil_metal_plan_kernels(handle.as_ptr(), variants.as_mut_ptr()) };
            if variants[0] == 0x840 {
                #[cfg(test)]
                let pipeline = if KH_INSTALL_FAIL.get() {
                    Ok(None)
                } else {
                    bf16_tile()
                };
                #[cfg(not(test))]
                let pipeline = bf16_tile();
                if !matches!(pipeline, Ok(Some(p))
                    if unsafe { tensil_metal_use_kernel(handle.as_ptr(), p.as_ptr(), 14) })
                {
                    unsafe { tensil_metal_note_fallback(c"project_tile".as_ptr()) };
                }
            }
        }
        // One-row Q, K, V, O and the head on the 10-core base M2 run Kh's generated tile (slot 15), which won B8 and
        // gives the stock bits. A failed install keeps the stock tile and counts one fallback.
        #[cfg(not(tensil_cubecl))]
        if rows.contains(&1)
            && matches!((inputs, width), (1536, 1536) | (1536, 256) | (1536, 151936))
            && !m2_decode_tile_stock()?
            && m2_10_core()
        {
            let mut variants = [0u32; 13];
            unsafe { tensil_metal_plan_kernels(handle.as_ptr(), variants.as_mut_ptr()) };
            if variants[0] == 0x840 {
                #[cfg(test)]
                let pipeline = if KH_INSTALL_FAIL.get() {
                    Ok(None)
                } else {
                    bf16_tile()
                };
                #[cfg(not(test))]
                let pipeline = bf16_tile();
                if !matches!(pipeline, Ok(Some(p))
                    if unsafe { tensil_metal_use_kernel(handle.as_ptr(), p.as_ptr(), 15) })
                {
                    unsafe { tensil_metal_note_fallback(c"project_tile".as_ptr()) };
                }
            }
        }
        #[cfg(tensil_cubecl)]
        {
            let mut variants = [0u32; 13];
            unsafe { tensil_metal_plan_kernels(handle.as_ptr(), variants.as_mut_ptr()) };
            for (slot, variant) in (0..).zip(variants) {
                let pipeline = match (slot, variant) {
                    (_, 0) => continue,
                    (0 | 1 | 12, 0x840) => bf16_tile()?,
                    (0 | 1 | 12, _) => generated_row(c"project_tile", || tile::source(variant))?,
                    (2 | 3, _) => mlp_tile(slot == 3)?,
                    (4, _) => gate_up_prefill()?,
                    (5..=8, _) => {
                        #[cfg(test)]
                        if STOCK_COPY.get() {
                            continue;
                        }
                        static BUILT: [OnceLock<Result<usize>>; 6] = [const { OnceLock::new() }; 6];
                        let kind = slot - 5;
                        let quartet = variant == 2;
                        let index = kind as usize + 2 * usize::from(quartet);
                        let name = [
                            c"decode_gemv",
                            c"decode_gemv_residual",
                            c"decode_gemv_wide4",
                            c"decode_gemv_qkv",
                            c"decode_gemv_quartet",
                            c"decode_gemv_quartet_qkv",
                        ][index];
                        let pipeline = BUILT[index].get_or_init(|| {
                            #[cfg(test)]
                            if gemv_miss == slot + 10 {
                                return Err(Error::Device("forced generated GEMV failure"));
                            }
                            Ok(
                                build_row_pipeline(name, &gemv::source(kind, quartet)?)?.as_ptr()
                                    as usize,
                            )
                        });
                        NonNull::new(pipeline.map_err(|_| gemv_failure())? as *mut c_void)
                    }
                    (11, _) => generated_mpp(c"expand", || mpp::expand_source(variant))?,
                    _ => {
                        static BUILT: [RowPipeline; 21] = [const { RowPipeline::new() }; 21];
                        let cache = BUILT
                            .get(variant as usize)
                            .ok_or(Error::Unsupported("Metal projection variant"))?;
                        let name = match variant {
                            1 | 2 => c"project_f32",
                            3 | 4 => c"project_fp4",
                            17 | 20 => c"project_mx_vec",
                            _ => c"project_int",
                        };
                        NonNull::new(cached_row_pipeline(
                            cache,
                            std::ptr::null_mut,
                            name,
                            || project::source(variant),
                        )?)
                    }
                };
                if let Some(pipeline) = pipeline {
                    if !unsafe { tensil_metal_use_kernel(handle.as_ptr(), pipeline.as_ptr(), slot) }
                    {
                        if (5..=8).contains(&slot) {
                            return Err(gemv_failure());
                        }
                        return Err(Error::Device(
                            "could not prepare a generated Metal projection kernel",
                        ));
                    }
                }
            }
        }
        let gemm = if unsafe { tensil_metal_plan_simdgroup_gemm(handle.as_ptr()) } {
            generated_gemm()?
        } else {
            None
        };
        if let Some(gemm) = gemm {
            unsafe { tensil_metal_use_gemm(handle.as_ptr(), gemm.as_ptr()) }
        }
        #[cfg(tensil_cubecl)]
        if !bf16_inputs
            && !fused
            && matches!(layer.0.host, Weights::DenseBf16 { .. })
            && *rows.end() >= 32
            && inputs % 16 == 0
            && offset % 16 == 0
            && width % 64 == 0
            && (*rows.end() * inputs.max(width)) as u64 <= u32::MAX as u64
            && (inputs * width) as u64 <= u32::MAX as u64
        {
            if let Some(gemm) = f32_gemm()? {
                unsafe { tensil_metal_use_gemm(handle.as_ptr(), gemm.as_ptr()) }
                if let Some((partial, sum)) = f32_splitk()? {
                    if !unsafe {
                        tensil_metal_use_splitk(handle.as_ptr(), partial.as_ptr(), sum.as_ptr())
                    } {
                        return Err(Error::Device("could not prepare the FP32 split-K GEMM"));
                    }
                }
            }
        }
        #[cfg(tensil_cubecl)]
        if let Some(parts) = p32_splitk()?.filter(|_| rows.contains(&32)) {
            let tile = generated_row(c"project_tile", || tile::source(0x840 | tile::SPLIT))?;
            let sum = generated_row(c"p32_split_sum", tile::split_sum_source)?;
            // Tests that pin stock kernels get no generated ones, so no split.
            if let Some((tile, sum)) = tile.zip(sum) {
                if !unsafe {
                    tensil_metal_use_p32_split(handle.as_ptr(), parts, tile.as_ptr(), sum.as_ptr())
                } {
                    return Err(Error::Device(
                        "could not prepare the TENSIL_P32_SPLITK tile",
                    ));
                }
            }
        }
        #[cfg(not(tensil_cubecl))]
        p32_splitk()?;
        Ok(plan)
    }

    // The scratch this projection's TENSIL_P32_SPLITK planes need; 0 unsplit.
    pub(super) fn p32_bytes(&self) -> usize {
        unsafe { tensil_metal_p32_bytes(self.handle.as_ptr()) }
    }

    // The scratch this projection's split-K planes need for calls of at most `rows` rows; 0 unsplit.
    pub(super) fn splitk_bytes(&self, rows: usize) -> usize {
        unsafe {
            tensil_metal_splitk_bytes(self.handle.as_ptr(), rows.min(u32::MAX as usize) as u32)
        }
    }

    pub(super) fn drop_splitk(&self) {
        unsafe { tensil_metal_drop_splitk(self.handle.as_ptr()) }
    }

    pub(super) fn gate_up(
        gate: &Linear,
        up: &Linear,
        rows: &std::ops::RangeInclusive<usize>,
        bf16_inputs: bool,
    ) -> Result<Option<[Self; 2]>> {
        let (Weights::DenseBf16 { data: g, .. }, Weights::DenseBf16 { data: u, .. }) =
            (&gate.0.host, &up.0.host)
        else {
            unreachable!()
        };
        let Ok(mut weights) = Buffer::<u16>::new(g.len() + u.len()) else {
            return Ok(None);
        };
        let (first, second) = weights.as_mut_slice().split_at_mut(g.len());
        first.copy_from_slice(g);
        second.copy_from_slice(u);
        Ok(Some([
            Self::with_storage(gate, rows, false, Some((&weights, 0)), bf16_inputs, false)?,
            Self::with_storage(
                up,
                rows,
                false,
                Some((&weights, size_of_val(g.as_slice()))),
                bf16_inputs,
                false,
            )?,
        ]))
    }
    #[cfg(test)]
    pub(super) fn run(
        &mut self,
        ws: &mut Workspace,
        x: &Buffer,
        r: Option<&Buffer>,
        out: &mut Buffer,
        n: u32,
    ) -> Result<()> {
        ws.2.lock().unwrap().check(true, 0)?;
        x.usage.host(true)?;
        if let Some(r) = r {
            r.usage.host(true)?;
        }
        out.usage.host(false)?;
        let done = unsafe {
            tensil_metal_run(
                self.handle.as_ptr(),
                ws.0.as_ptr(),
                x.handle.as_ptr(),
                r.map_or(std::ptr::null_mut(), |r| r.handle.as_ptr()),
                out.handle.as_ptr(),
                n,
            )
        };
        if done {
            out.usage.reset();
            Ok(())
        } else {
            Err(Error::Device("Metal dispatch failed"))
        }
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        unsafe { tensil_metal_drop_plan(self.handle.as_ptr()) }
    }
}

pub(super) struct Scratch {
    handles: Vec<NonNull<c_void>>,
    capacities: Vec<usize>,
}

// SAFETY: Scratch owns its buffers, and dispatch fences before releasing the borrow.
unsafe impl Send for Scratch {}

impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            handles: Vec::new(),
            capacities: Vec::new(),
        }
    }

    pub(super) fn reserve(&mut self, sizes: &[usize]) -> Result<()> {
        if sizes
            .iter()
            .any(|&n| n > isize::MAX as usize / size_of::<f32>())
        {
            return Err(Error::Invalid("Metal scratch too large"));
        }
        for (i, &words) in sizes.iter().enumerate() {
            if self.capacities.get(i).is_some_and(|&n| n >= words) {
                continue;
            }
            let buffer = NonNull::new(unsafe { tensil_metal_scratch(words.max(1)) })
                .ok_or(Error::Device("could not allocate Metal scratch"))?;
            if i == self.handles.len() {
                self.handles.push(buffer);
                self.capacities.push(words.max(1));
            } else {
                let old = std::mem::replace(&mut self.handles[i], buffer);
                self.capacities[i] = words;
                unsafe { tensil_metal_drop_buffer(old.as_ptr()) }
            }
        }
        Ok(())
    }

    pub(super) fn handles(&mut self, sizes: &[usize]) -> Option<&[NonNull<c_void>]> {
        let handles = self.handles.get(..sizes.len())?;
        self.capacities
            .iter()
            .zip(sizes)
            .all(|(have, need)| have >= need)
            .then_some(handles)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for handle in &self.handles {
            unsafe { tensil_metal_drop_buffer(handle.as_ptr()) }
        }
    }
}

#[repr(C)]
struct StageDesc {
    plan: NonNull<c_void>,
    kind: u32,
    param: u32,
    src: u32,
    dst: u32,
}

#[repr(C)]
pub(super) struct Prefill {
    pub first: u32,
    pub end: u32,
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub heads: u32,
    pub groups: u32,
    pub scale: f32,
}

/// Native pipelines for `WorkingPrecision::Bf16Inputs`: fused attention and RMSNorm with gain.
#[repr(C)]
pub(super) struct Bf16Stages {
    attention: *mut c_void,
    rms: *mut c_void,
    attention_out: *mut c_void,
    rms_out: *mut c_void,
}

// The generated row kernel `name` under `cubecl`, compiled once for the process; None without `cubecl`.
#[cfg_attr(not(tensil_cubecl), allow(unused_variables))]
fn generated_row(
    name: &std::ffi::CStr,
    source: impl FnOnce() -> Result<std::ffi::CString>,
) -> Result<Option<NonNull<c_void>>> {
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated {
        return build_row_pipeline(name, &source()?).map(Some);
    }
    Ok(None)
}

fn build_row_pipeline(name: &std::ffi::CStr, source: &std::ffi::CStr) -> Result<NonNull<c_void>> {
    let pipeline = unsafe { tensil_metal_generated_pipeline(source.as_ptr(), name.as_ptr()) };
    NonNull::new(pipeline).ok_or(Error::Device("could not prepare a generated Metal kernel"))
}

#[cfg(test)]
thread_local!(static FAIL_SOURCE: std::cell::Cell<Option<&'static std::ffi::CStr>> = const { std::cell::Cell::new(None) });

#[cfg(test)]
fn fail_source<T>(name: &'static std::ffi::CStr, prepare: impl FnOnce() -> T) -> T {
    let count = || {
        let route = bf16_route(false);
        let (_, map) = route.split_once("\"implementation_fallbacks\":{").unwrap();
        let (map, _) = map.split_once('}').unwrap();
        let key = format!("\"{}\":", name.to_str().unwrap());
        map.split(',')
            .find_map(|entry| entry.strip_prefix(&key))
            .map_or(0, |n| n.parse::<usize>().unwrap())
    };
    let before = count();
    FAIL_SOURCE.set(Some(name));
    let plan = prepare();
    assert!(FAIL_SOURCE.get().is_none());
    assert_eq!(count(), before + 1, "{name:?}");
    plan
}

#[cfg(test)]
unsafe extern "C" {
    safe fn tensil_metal_apple7() -> bool;
}

fn optional_source(
    name: &'static std::ffi::CStr,
    source: Result<std::ffi::CString>,
) -> Result<Option<std::ffi::CString>> {
    #[cfg(test)]
    let source = if FAIL_SOURCE.get() == Some(name) {
        FAIL_SOURCE.set(None);
        Err(Error::Device("forced Metal source failure"))
    } else {
        source
    };
    if cfg!(tensil_cubecl) {
        return Ok(Some(source?));
    }
    Ok(source
        .inspect_err(|err| {
            use std::io::Write;
            static LOGGED: Mutex<Vec<&'static std::ffi::CStr>> = Mutex::new(Vec::new());
            let mut logged = LOGGED.lock().unwrap();
            if !logged.contains(&name) {
                logged.push(name);
                let _ = writeln!(std::io::stderr(), "Metal {name:?}: {err}; using stock");
            }
        })
        .ok())
}

fn qualified_row(
    name: &'static std::ffi::CStr,
    source: impl FnOnce() -> Result<std::ffi::CString>,
    m2: bool,
) -> Result<Option<NonNull<c_void>>> {
    if cfg!(tensil_cubecl) || !m2 || !m2_defaults() {
        return generated_row(name, source);
    }
    let Some(source) = optional_source(name, source())? else {
        unsafe { tensil_metal_note_fallback(name.as_ptr()) };
        return Ok(None);
    };
    let pipeline = unsafe { tensil_metal_generated_pipeline(source.as_ptr(), name.as_ptr()) };
    if pipeline.is_null() {
        unsafe { tensil_metal_note_fallback(name.as_ptr()) };
    }
    Ok(NonNull::new(pipeline))
}

// Whether the generated MPP kernels are eligible here; ineligible keeps stock, decided before any lowering.
#[cfg(tensil_cubecl)]
fn mpp_allowed() -> bool {
    #[cfg(test)]
    if MPP_INELIGIBLE.get() {
        return false;
    }
    unsafe { tensil_metal_generated_mpp_allowed() }
}

#[cfg(all(test, tensil_cubecl))]
thread_local!(static MPP_INELIGIBLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

// The P512 limb kernels and gate_up_prefill under `cubecl`, generated; None keeps the stock set.
fn limb_pipelines() -> Result<Option<[NonNull<c_void>; 5]>> {
    #[cfg(tensil_cubecl)]
    if unsafe { tensil_metal_mlp_stock() } && mpp_allowed() {
        let mut made = Vec::new();
        for (kind, name) in [
            c"mlp_guard_reset",
            c"mlp_decompose",
            c"mlp_local_three",
            c"mlp_native_fallback",
        ]
        .into_iter()
        .enumerate()
        {
            match generated_mpp(name, || mpp::limb_source(kind as u32))? {
                Some(p) => made.push(p),
                None => return Ok(None),
            }
        }
        if let Some(point) = gate_up_prefill()? {
            made.push(point);
            return Ok(made.try_into().ok());
        }
    }
    Ok(None)
}

// generated_row for a kernel that runs MPP `matmul2d`, built as the stock MPP kernels are.
#[cfg(tensil_cubecl)]
fn generated_mpp(
    name: &std::ffi::CStr,
    source: impl FnOnce() -> Result<std::ffi::CString>,
) -> Result<Option<NonNull<c_void>>> {
    #[cfg(test)]
    if STOCK_COPY.get() {
        return Ok(None);
    }
    if !mpp_allowed() {
        return Ok(None);
    }
    let source = source()?;
    let pipeline = unsafe { tensil_metal_mpp_pipeline(source.as_ptr(), name.as_ptr()) };
    NonNull::new(pipeline).map(Some).ok_or(Error::Device(
        "could not prepare a generated Metal MPP kernel",
    ))
}

// Each native builder retains one result for the process and ignores later source arguments.
#[cfg(tensil_cubecl)]
fn cached_pipeline<T>(
    slot: &RowPipeline,
    error: &'static str,
    build: impl FnOnce() -> Result<*mut T>,
) -> Result<Option<NonNull<T>>> {
    let pipeline = slot.get_or_build(|| {
        let pipeline = NonNull::new(build()?).ok_or(Error::Device(error))?;
        Ok(pipeline.as_ptr() as usize)
    })?;
    Ok(NonNull::new(pipeline as *mut T))
}

// The generated split-decode pipelines under `cubecl`, built once for the process; None keeps stock.
fn split_pipelines() -> Result<Option<NonNull<c_void>>> {
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal split decode",
            || {
                let sources = (0..tensil_metal_split_kernels())
                    .map(decode::split_source)
                    .collect::<Result<Vec<_>>>()?;
                let pointers: Vec<_> = sources.iter().map(|s| s.as_ptr()).collect();
                Ok(unsafe { tensil_metal_split_generated(pointers.as_ptr()) }.cast_mut())
            },
        );
    }
    Ok(None)
}

// The fused decode attention: under `cubecl` generated from the route's mode, built once for the process.
fn decode_pipeline(bf16: bool) -> Result<Option<NonNull<c_void>>> {
    let stock = NonNull::new(unsafe { tensil_metal_decode_attention(std::ptr::null()) });
    if !cfg!(tensil_cubecl)
        && !bf16
        && stock.is_none()
        && !tensil_metal_capability()
        && !tensil_metal_decode_split()
        && tensil_metal_m2_prefill()
    {
        static ORDERED: OnceLock<Option<usize>> = OnceLock::new();
        let pipeline = ORDERED.get_or_init(|| {
            let source = optional_source(c"decode_attention", decode::source(1)).ok()??;
            NonNull::new(unsafe { tensil_metal_decode_attention(source.as_ptr()) })
                .map(|p| p.as_ptr() as usize)
        });
        if pipeline.is_none() {
            unsafe { tensil_metal_note_fallback(c"decode_attention".as_ptr()) };
        }
        return Ok(pipeline.and_then(|p| NonNull::new(p as *mut c_void)));
    }
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated && stock.is_some() {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal decode attention",
            || {
                let source = decode::source(tensil_metal_decode_mode())?;
                Ok(unsafe { tensil_metal_decode_attention(source.as_ptr()) })
            },
        );
    }
    Ok(stock)
}

// The BF16-input attention and RMSNorm stages: under `cubecl` generated, built once for the process.
fn bf16_stages() -> Result<Option<NonNull<Bf16Stages>>> {
    let stock = NonNull::new(tensil_metal_bf16_stages().cast_mut());
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated && stock.is_some() {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal BF16 attention",
            || {
                let sources = [
                    flash::source(1)?,
                    norm::gain_bf16_source(false)?,
                    flash::source(2)?,
                    norm::gain_bf16_source(true)?,
                ];
                let pointers = sources.each_ref().map(|s| s.as_ptr());
                Ok(unsafe { tensil_metal_bf16_stages_generated(pointers.as_ptr()) }.cast_mut())
            },
        );
    }
    Ok(stock)
}

// The fp16x2 kernels under `cubecl`, all generated, built once for the process; None keeps
// stock, as does a process without the stock set.
fn fp16x2_kernels() -> Result<Option<NonNull<c_void>>> {
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated && tensil_metal_fp16x2_bytes() != 0 && mpp_allowed() {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal fp16x2 kernels",
            || {
                let sources = [
                    fp16x2::split_source()?,
                    mpp::fp16x2_source(0)?,
                    mpp::fp16x2_source(1)?,
                    mpp::fp16x2_source(2)?,
                    mpp::fp16x2_source(3)?,
                ];
                let pointers = sources.each_ref().map(|s| s.as_ptr());
                Ok(unsafe { tensil_metal_fp16x2_generated(pointers.as_ptr()) }.cast_mut())
            },
        );
    }
    Ok(None)
}

// flash_f32 under TENSIL_PREFILL_ATTN=flash: under `cubecl` generated, built once for the process.
fn flash_f32_pipeline() -> Result<Option<NonNull<c_void>>> {
    let stock = NonNull::new(unsafe { tensil_metal_flash_f32(std::ptr::null()) });
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated && stock.is_some() {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal flash attention",
            || {
                let source = flash::source(0)?;
                Ok(unsafe { tensil_metal_flash_f32(source.as_ptr()) })
            },
        );
    }
    Ok(stock)
}

// prefill8 for fused causal prefill attention: under `cubecl` the generated variants, one per key
// capacity, built once for the process.
fn prefill_pipeline() -> Result<Option<NonNull<c_void>>> {
    let stock = NonNull::new(unsafe { tensil_metal_prefill_pipeline() });
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated && stock.is_some() {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal prefill attention",
            || {
                let variant = unsafe { tensil_metal_prefill_variant() };
                let sources = prefill::CAPACITIES
                    .iter()
                    .map(|&cap| prefill::source(cap, variant & 1 != 0, variant & 2 != 0, false))
                    .collect::<Result<Vec<_>>>()?;
                let pointers: Vec<_> = sources.iter().map(|s| s.as_ptr()).collect();
                Ok(unsafe { tensil_metal_prefill_generated(pointers.as_ptr(), pointers.len()) })
            },
        );
    }
    Ok(stock)
}

#[cfg(not(tensil_cubecl))]
const M5_V_TAGS: bool = false;

#[cfg(not(tensil_cubecl))]
static V_TAG_PAIR: OnceLock<usize> = OnceLock::new();

#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(static V_TAGS: std::cell::Cell<bool> = const { std::cell::Cell::new(M5_V_TAGS) });

#[cfg(not(tensil_cubecl))]
fn m5_v_tags() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M5_V_TAGS").map(|v| v == "stock")) {
        Some(false) => Err(Error::Unsupported("TENSIL_M5_V_TAGS: expected stock")),
        Some(true) => Ok(false),
        #[cfg(not(test))]
        None => Ok(M5_V_TAGS),
        #[cfg(test)]
        None => Ok(V_TAGS.get()),
    }
}

fn v_tag_pipelines() -> Result<Option<NonNull<c_void>>> {
    #[cfg(tensil_cubecl)]
    let generated = tensil_metal_m5_max();
    #[cfg(all(test, tensil_cubecl))]
    let generated = generated && !STOCK_COPY.get();
    #[cfg(not(tensil_cubecl))]
    let generated = m5_40_core() && !tensil_metal_capability() && m5_v_tags()?;
    if !generated {
        return Ok(None);
    }
    let build = || -> Result<*mut c_void> {
        let reg = unsafe { tensil_metal_prefill_variant() } & 2 != 0;
        let Some(writer) = optional_source(c"post_vtags", prefill::tag_source())? else {
            return Ok(std::ptr::null_mut());
        };
        let Some(attention) =
            optional_source(c"prefill8_vtags", prefill::source(520, true, reg, true))?
        else {
            return Ok(std::ptr::null_mut());
        };
        Ok(unsafe { tensil_metal_vtags_generated(writer.as_ptr(), attention.as_ptr()) })
    };
    #[cfg(tensil_cubecl)]
    {
        static BUILT: RowPipeline = RowPipeline::new();
        cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal V-tag pipelines",
            build,
        )
    }
    #[cfg(not(tensil_cubecl))]
    {
        let pair = V_TAG_PAIR.get_or_init(|| {
            let pair = build().unwrap_or(std::ptr::null_mut());
            if pair.is_null() {
                unsafe { tensil_metal_note_fallback(c"v_tags".as_ptr()) };
            }
            pair as usize
        });
        Ok(NonNull::new(*pair as *mut c_void))
    }
}

// TENSIL_PREFILL_RMS=lanes runs multi-row 1536-wide RMSNorm with each row summed as the one-row
// rms_single sums it, so a prefill row normalises bit for bit as decode does; without `cubecl` only the base
// M2 has it. Unset, the base M2's prefill default decides.
pub(crate) fn lanes_rms() -> bool {
    #[cfg(test)]
    if let Some(lanes) = LANES_RMS.get() {
        return lanes;
    }
    match std::env::var_os("TENSIL_PREFILL_RMS") {
        Some(v) => v == "lanes",
        None => m2_prefill().is_some(),
    }
}

// The base M2's prefill default changes rounding in two places, lanes RMSNorm (with and without gain) and
// attn_f32, so one check per process builds all three kernels before any plan uses them and turns the whole
// default on or off: a failure is logged once and keeps today's route for post_qkv and the MLP kernels too.
// A kernel that fails later fails its prepare.
// TENSIL_M2_PREFILL=stock keeps today's route for every part of this default, here and in backend.mm.
// Returns attn_f32 when the default is on.
fn m2_prefill() -> Option<NonNull<c_void>> {
    if !m2_prefill_wanted() {
        return None;
    }
    let attn = *M2_PREFILL.get_or_init(|| {
        let chosen = (|| {
            #[cfg(tensil_metal_test_hooks)]
            if std::env::var_os("TENSIL_METAL_TEST_PREFILL_FAIL").is_some() {
                return None;
            }
            lanes_pipeline().ok()?;
            lanes_gain_pipeline().ok()?;
            Some(attn_f32_pipeline().ok()?.as_ptr() as usize)
        })();
        if chosen.is_none() {
            eprintln!("tensil: the base M2 prefill default is unavailable; using the stock route");
        }
        chosen
    });
    attn.and_then(|p| NonNull::new(p as *mut c_void))
}

static M2_PREFILL: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

// The 10-core base M2 without TENSIL_M2_PREFILL.
fn m2_prefill_wanted() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    m2_10_core() && !*SET.get_or_init(|| std::env::var_os("TENSIL_M2_PREFILL").is_some())
}

// The default after its check, read by backend.mm for post_qkv and the MLP route.
#[no_mangle]
pub(crate) extern "C" fn tensil_metal_m2_prefill() -> bool {
    m2_prefill().is_some()
}

// For the route record: 0 off this GPU or under TENSIL_M2_PREFILL, 1 not yet chosen, 2 today's route after a
// failed check, 3 the default.
#[no_mangle]
extern "C" fn tensil_metal_m2_prefill_state() -> u32 {
    if !m2_prefill_wanted() {
        return 0;
    }
    match M2_PREFILL.get() {
        None => 1,
        Some(None) => 2,
        Some(Some(_)) => 3,
    }
}

fn lanes_pipeline() -> Result<*mut c_void> {
    static BUILT: RowPipeline = RowPipeline::new();
    BUILT.generated(c"rms_lanes", || norm::source(false, false, true))
}

fn lanes_gain_pipeline() -> Result<*mut c_void> {
    static BUILT: RowPipeline = RowPipeline::new();
    BUILT.generated(c"rms_lanes_gain", || norm::source(false, true, true))
}

// TENSIL_FP32_GEMM=mma runs FP32 projections of 32 rows or more with BF16 weights through the generated
// simdgroup-matrix GEMM with FP32 x, built once for the process. It sums in another order than the
// default kernels. Any other value makes each plan that would take it fail to prepare; without `cubecl`
// the variable is ignored.
// TENSIL_FP32_SPLITK=1 also splits K across threadgroups in its 32-row residual projections, such as
// down at P32, and sums the parts in a fixed order in a second pass; any other value fails the same way.
#[cfg(tensil_cubecl)]
fn f32_gemm() -> Result<Option<NonNull<c_void>>> {
    match std::env::var_os("TENSIL_FP32_GEMM") {
        None => return Ok(None),
        Some(v) if v == "mma" => {}
        Some(_) => return Err(Error::Invalid("invalid TENSIL_FP32_GEMM: expected mma")),
    }
    static BUILT: RowPipeline = RowPipeline::new();
    cached_pipeline(&BUILT, "could not prepare the FP32 Metal GEMM", || {
        let sources = (gemm::VARIANTS..gemm::VARIANTS + gemm::F32_VARIANTS)
            .map(gemm::source)
            .collect::<Result<Vec<_>>>()?;
        let pointers: Vec<_> = sources.iter().map(|s| s.as_ptr()).collect();
        let gemm = unsafe { tensil_metal_f32_gemm_generated(pointers.as_ptr(), copy4()?) };
        Ok(gemm.cast_mut())
    })
}

// TENSIL_P32_SPLITK=N, 2 to 16, splits K into N parts in the 32-row Q, K, V, O and down projections that
// would run project_tile, and adds the parts in a fixed order in a second pass that also runs the following
// bias or residual add. It sums in another order than project_tile. Its kernels are generated, so without
// `cubecl` any value fails every projection's prepare, as does a value outside 2 to 16 with it.
fn p32_splitk() -> Result<Option<u32>> {
    let Some(v) = std::env::var_os("TENSIL_P32_SPLITK") else {
        return Ok(None);
    };
    match v.to_str().and_then(|s| s.parse::<u32>().ok()) {
        Some(n @ 2..=16) if cfg!(tensil_cubecl) => Ok(Some(n)),
        Some(2..=16) => Err(Error::Unsupported(
            "TENSIL_P32_SPLITK needs the cubecl feature",
        )),
        _ => Err(Error::Invalid(
            "invalid TENSIL_P32_SPLITK: expected 2 to 16",
        )),
    }
}

#[cfg(tensil_cubecl)]
fn f32_splitk() -> Result<Option<(NonNull<c_void>, NonNull<c_void>)>> {
    match std::env::var_os("TENSIL_FP32_SPLITK") {
        None => Ok(None),
        Some(v) if v == "1" => {
            let partial = generated_row(c"gemm_bf16", || gemm::source(gemm::SPLITK))?;
            let sum = generated_row(c"splitk_sum", gemm::splitk_sum_source)?;
            // Tests that pin stock kernels get no generated ones, so no split.
            Ok(partial.zip(sum))
        }
        Some(_) => Err(Error::Invalid("invalid TENSIL_FP32_SPLITK: expected 1")),
    }
}

// TENSIL_FP32_ATTN=simd runs FP32 causal prefill attention of 32-row multiples through the generated
// attn_f32 kernel, which sums in another order than prefill8, including the 512-row site the M5 Max route
// would otherwise run through V tags. Every FP32 plan with fused prefill attention reads it when it prepares,
// even one whose queries never reach 32, and any other value fails that prepare; without `cubecl` it is
// ignored except on the base M2. With TENSIL_FP32_ATTN and TENSIL_PREFILL_ATTN unset, the base M2's prefill
// default decides.
fn attn_f32() -> Result<Option<NonNull<c_void>>> {
    match std::env::var_os("TENSIL_FP32_ATTN") {
        None if std::env::var_os("TENSIL_PREFILL_ATTN").is_some() => return Ok(None),
        None => return Ok(m2_prefill()),
        _ if !cfg!(tensil_cubecl) && !m2_defaults() => return Ok(None),
        Some(v) if v == "simd" => {}
        Some(_) => return Err(Error::Invalid("invalid TENSIL_FP32_ATTN: expected simd")),
    }
    attn_f32_pipeline().map(Some)
}

// A kernel that fails its check fails every later prepare without building again.
fn attn_f32_pipeline() -> Result<NonNull<c_void>> {
    static BUILT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let pipeline = *BUILT.get_or_init(|| {
        let Ok(source) = attn_f32::source() else {
            return 0;
        };
        let pipeline =
            unsafe { tensil_metal_generated_pipeline(source.as_ptr(), c"attn_f32".as_ptr()) };
        match !pipeline.is_null() && unsafe { tensil_metal_check_attn_f32(pipeline) } {
            true => pipeline as usize,
            false => 0,
        }
    });
    NonNull::new(pipeline as *mut c_void)
        .ok_or(Error::Device("could not prepare the FP32 Metal attention"))
}

#[cfg(tensil_cubecl)]
fn copy4() -> Result<*mut c_void> {
    let copy = gemm::copy_source()?;
    let copy = unsafe { tensil_metal_generated_pipeline(copy.as_ptr(), c"copy4".as_ptr()) };
    if copy.is_null() {
        return Err(Error::Device("could not prepare the generated Metal copy4"));
    }
    Ok(copy)
}

// The generated simdgroup-matrix BF16 GEMM variants under `cubecl`, built once for the process.
fn generated_gemm() -> Result<Option<NonNull<c_void>>> {
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated {
        static BUILT: RowPipeline = RowPipeline::new();
        return cached_pipeline(
            &BUILT,
            "could not prepare the generated Metal BF16 GEMM",
            || {
                let sources = (0..gemm::VARIANTS)
                    .map(gemm::source)
                    .collect::<Result<Vec<_>>>()?;
                let pointers: Vec<_> = sources.iter().map(|s| s.as_ptr()).collect();
                let gemm = unsafe { tensil_metal_bf16_gemm_generated(pointers.as_ptr(), copy4()?) };
                Ok(gemm.cast_mut())
            },
        );
    }
    Ok(None)
}

// The generated kernel takes stock's place wherever a route has it. Should it fail to compile, the plan runs
// the bias, RoPE and append as separate stages, as on routes without it; the base M2's default keeps stock,
// its bit twin.
pub(super) fn post_qkv_pipeline(bf16: bool) -> *mut c_void {
    #[cfg(all(test, tensil_cubecl))]
    if QKV_REFERENCE.get() == Some(QkvReference::Separate) {
        return std::ptr::null_mut();
    }
    let stock = if bf16 {
        tensil_metal_post_qkv_any()
    } else {
        tensil_metal_post_qkv_pipeline()
    };
    #[cfg(all(test, tensil_cubecl))]
    let generated = QKV_REFERENCE.get() != Some(QkvReference::Stock);
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(not(tensil_cubecl))]
    let generated = tensil_metal_m2_prefill();
    if generated && !stock.is_null() {
        static BUILT: RowPipeline = RowPipeline::new();
        return BUILT
            .generated(c"post_qkv", qkv::source)
            .unwrap_or_else(|_| {
                unsafe { tensil_metal_note_fallback(c"post_qkv".as_ptr()) };
                if cfg!(tensil_cubecl) {
                    std::ptr::null_mut()
                } else {
                    stock
                }
            });
    }
    stock
}

#[cfg(not(tensil_cubecl))]
fn m5_post_qkv() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M5_POST_QKV").map(|v| v == "stock")) {
        Some(false) => Err(Error::Unsupported("TENSIL_M5_POST_QKV: expected stock")),
        Some(true) => Ok(false),
        None => Ok(M5_POST_QKV),
    }
}

#[cfg(not(tensil_cubecl))]
const M5_POST_QKV: bool = false;

#[repr(C)]
pub(super) struct GateUp {
    pipeline: NonNull<c_void>,
    first: usize,
    scratch: usize,
}

/// Stage indices of three projections that run as one GEMM at `first`, and the scratch slot
/// that holds the second and third results until their own stages copy them out.
#[repr(C)]
pub(super) struct Joined {
    pub first: usize,
    pub second: usize,
    pub third: usize,
    pub scratch: usize,
}

#[repr(C)]
pub(super) struct P512SwiGlu {
    pub first: usize,
    pub forward_down: bool,
}

#[derive(Default)]
pub(super) struct SwiGlu {
    pub stages: Vec<P512SwiGlu>,
    strict: Option<NonNull<c_void>>,
    // The gate/up matches that would have run the strict epilogue had its pipelines built.
    pub strict_missing: Vec<usize>,
    // The plan's scratch limit has room for the fp16x2 planes.
    pub fp16x2: bool,
}

impl SwiGlu {
    pub(super) fn prepare_strict(&mut self) -> Result<bool> {
        self.strict = NonNull::new(unsafe { tensil_metal_strict_swiglu() });
        #[cfg(all(test, tensil_cubecl))]
        let generated = !STOCK_COPY.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let generated = true;
        #[cfg(tensil_cubecl)]
        if generated && self.strict.is_some() && mpp_allowed() {
            let (product, copy) = (mpp::strict_source(false)?, mpp::strict_source(true)?);
            let set =
                unsafe { tensil_metal_strict_swiglu_generated(product.as_ptr(), copy.as_ptr()) };
            self.strict = Some(NonNull::new(set.cast_mut()).ok_or(Error::Device(
                "could not prepare the generated Metal strict SwiGLU",
            ))?);
        }
        Ok(self.strict.is_some())
    }

    pub(super) fn uses_limbs(&self) -> bool {
        self.strict.is_none() && !self.stages.is_empty()
    }
}

impl Stage {
    /// Whether this is a projection the fp16x2 kernels of this shape would take, and whether the pipelines its
    /// default path needs built, so that they can.
    pub(super) fn fp16x2(&self, inputs: u32, width: u32) -> (bool, bool) {
        let Stage::Projection(p) = self else {
            return (false, false);
        };
        let plan = p.handle.as_ptr();
        unsafe {
            (
                tensil_metal_fp16x2_site(plan, inputs, width),
                tensil_metal_fp16x2_weights(plan, inputs, width),
            )
        }
    }
}

fn bf16_tile() -> Result<Option<NonNull<c_void>>> {
    static BUILT: RowPipeline = RowPipeline::new();
    cached_twin(&BUILT, c"project_tile", || tile::source(0x840))
}

fn mlp_tile(wide: bool) -> Result<Option<NonNull<c_void>>> {
    static BUILT: [RowPipeline; 2] = [const { RowPipeline::new() }; 2];
    let name = if wide { c"expand16" } else { c"mlp_k64" };
    cached_twin(&BUILT[wide as usize], name, || mlp::source(wide))
}

fn gate_up_prefill() -> Result<Option<NonNull<c_void>>> {
    static BUILT: RowPipeline = RowPipeline::new();
    cached_twin(&BUILT, c"gate_up_prefill", || gate::source(true))
}

// A generated kernel with a hand-written bit twin, built once per process in plain builds too, where
// cached_row_pipeline would hand back the stock pipeline. Callers decide where it is eligible.
fn cached_twin(
    slot: &RowPipeline,
    name: &std::ffi::CStr,
    source: impl FnOnce() -> Result<std::ffi::CString>,
) -> Result<Option<NonNull<c_void>>> {
    if cfg!(tensil_cubecl) {
        cached_row_pipeline(slot, std::ptr::null_mut, name, source)
    } else {
        slot.generated(name, source)
    }
    .map(NonNull::new)
}

fn m2_default(setting: &'static str) -> Result<bool> {
    if cfg!(tensil_cubecl) || !m2_10_core() {
        return Ok(false);
    }
    match std::env::var_os(setting) {
        None => Ok(true),
        Some(v) if v == "stock" => Ok(false),
        Some(_) => Err(Error::Unsupported(setting)),
    }
}

impl GateUp {
    pub(super) fn new(first: usize, scratch: usize) -> Result<Option<Self>> {
        static BUILT: RowPipeline = RowPipeline::new();
        let stock = || unsafe { tensil_metal_gate_up_pipeline() };
        let pipeline = if m2_default("TENSIL_M2_GATE_UP")? {
            optional_twin(&BUILT, c"gate_up_direct", || gate::source(false))
                .map_or_else(stock, NonNull::as_ptr)
        } else {
            cached_row_pipeline(&BUILT, stock, c"gate_up_direct", || gate::source(false))
                .inspect_err(|_| unsafe { tensil_metal_note_fallback(c"gate_up_direct".as_ptr()) })
                .unwrap_or(std::ptr::null_mut())
        };
        Ok(NonNull::new(pipeline).map(|pipeline| Self {
            pipeline,
            first,
            scratch,
        }))
    }
}

pub(super) enum Stage {
    Copy(CopyPlan, u32),
    Append(AppendPlan),
    RelativeBias,
    Projection(Plan),
    Point(PointPlan),
    Scan(ScanPlan),
    Index(IndexPlan),
    Indexed(BankPlan),
    View(ViewPlan),
    Concat(ConcatPlan, u32),
    Matmul(MatmulPlan, u32),
    Conv2d(ConvPlan, u32),
    Embedding(EmbeddingPlan, Arc<DeviceWeights>),
}

#[repr(C)]
pub(super) struct EmbeddingPlan {
    pipeline: NonNull<c_void>,
    weights: NonNull<c_void>,
    dims: [u32; 3],
    // One row, plus the two prefill sizes when enabled.
    m2: *mut c_void,
    // Run only for 1 or 32 rows.
    m5: *mut c_void,
    prefill: bool,
}

#[repr(C)]
pub(super) struct ConvPlan {
    pipeline: NonNull<c_void>,
    spec: crate::conv::ConvSpec,
}

#[repr(C)]
pub(super) struct ConcatPlan {
    pipeline: NonNull<c_void>,
    sides: [u32; 2],
}

impl Stage {
    pub(super) fn embedding(w: &Linear) -> Result<Self> {
        let format = w.encoded_parts().0;
        #[cfg(all(test, tensil_cubecl))]
        let stock = STOCK_EMBEDDING.get();
        #[cfg(all(not(test), tensil_cubecl))]
        let stock = false;
        #[cfg(tensil_cubecl)]
        let pipeline = if stock {
            unsafe { tensil_metal_embedding_pipeline() }
        } else {
            let source = embed::source(format)?;
            unsafe { tensil_metal_generated_pipeline(source.as_ptr(), c"embedding".as_ptr()) }
        };
        #[cfg(not(tensil_cubecl))]
        let pipeline = unsafe { tensil_metal_embedding_pipeline() };
        let pipeline =
            NonNull::new(pipeline).ok_or(Error::Device("could not prepare Metal embedding"))?;
        let weights = w.device_weights()?;
        let (width, vocab) = w.widths();
        let m2 = if !cfg!(tensil_cubecl)
            && !m2_embedding_stock()?
            && (format, width, vocab) == (1, 1536, 151936)
        {
            qualified_row(c"embedding", || embed::source(format), m2_10_core())?
        } else {
            None
        };
        let m5 = if !cfg!(tensil_cubecl)
            && (format, width, vocab) == (1, 1536, 151936)
            && tensil_metal_m5_max()
            && !m5_embedding_stock()?
        {
            optional_source(c"embedding", embed::source(format))?
                .map(|source| unsafe {
                    tensil_metal_generated_pipeline(source.as_ptr(), c"embedding".as_ptr())
                })
                .filter(|pipeline| !pipeline.is_null())
                .unwrap_or_else(|| {
                    unsafe { tensil_metal_note_fallback(c"embedding".as_ptr()) };
                    std::ptr::null_mut()
                })
        } else {
            std::ptr::null_mut()
        };
        let dims = [
            width as u32,
            vocab
                .try_into()
                .map_err(|_| Error::Unsupported("Metal vocabulary exceeds 32 bits"))?,
            format,
        ];
        Ok(Self::Embedding(
            EmbeddingPlan {
                pipeline,
                weights: weights.0,
                dims,
                m2: m2.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                m5,
                prefill: m2.is_some() && m2_default("TENSIL_M2_EMBEDDING_PREFILL")?,
            },
            weights,
        ))
    }

    // `batch` is the batch of a conv whose batch is fixed.
    pub(super) fn conv2d(
        spec: crate::conv::ConvSpec,
        rhs: u32,
        batch: Option<usize>,
    ) -> Result<Self> {
        let row = M2_CONV
            .iter()
            .find(|&&(n, input, filter, output, groups, step, pad, _)| {
                batch == Some(n)
                    && (spec.input, spec.filter, spec.output, spec.groups)
                        == (input, filter, output, groups)
                    && (spec.stride, spec.padding, spec.dilation) == ([step; 2], [pad; 2], [1; 2])
            });
        let mode = if cfg!(tensil_cubecl) {
            None
        } else {
            m2_conv()?
        };
        let generated = match mode {
            Some(true) if row.is_some() && m2_defaults() => {
                Some(build_row_pipeline(c"conv2d", &conv::source(&spec)?)?)
            }
            Some(_) => None,
            None => {
                let won = row.is_some_and(|row| row.7) && m2_10_core();
                qualified_row(c"conv2d", || conv::source(&spec), won)?
            }
        };
        let pipeline = match generated {
            Some(pipeline) => pipeline,
            None => NonNull::new(unsafe { tensil_metal_conv2d_pipeline() })
                .ok_or(Error::Device("could not prepare Metal conv2d"))?,
        };
        #[cfg(all(test, tensil_cubecl))]
        CONV_PIPELINE.set(Some(pipeline));
        Ok(Self::Conv2d(ConvPlan { pipeline, spec }, rhs))
    }

    pub(super) fn concat(bytes: u32, sides: [u32; 2], fixed: bool) -> Result<Self> {
        static BUILT: [RowPipeline; 5] = [const { RowPipeline::new() }; 5];
        let slot = BUILT
            .get(bytes as usize)
            .ok_or(Error::Unsupported("Metal concat element size"))?;
        let stock = || unsafe { tensil_metal_concat_pipeline() };
        let pipeline = if fixed && !cfg!(tensil_cubecl) && m2_10_core() && concat_generated()? {
            qualified_row(c"concat_part", || copy::source(bytes), true)?
                .or_else(|| NonNull::new(stock()))
        } else {
            NonNull::new(cached_row_pipeline(slot, stock, c"concat_part", || {
                copy::source(bytes)
            })?)
        }
        .ok_or(Error::Device("could not prepare Metal concat"))?;
        Ok(Self::Concat(ConcatPlan { pipeline, sides }, bytes))
    }
}

#[cfg(all(test, not(tensil_cubecl)))]
mod concat_race {
    include!("concat_race.rs");
}

fn concat_generated() -> Result<bool> {
    match std::env::var("TENSIL_METAL_CONCAT").as_deref() {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok("stock") => Ok(false),
        Ok("generated") => Ok(true),
        _ => Err(Error::Unsupported(
            "TENSIL_METAL_CONCAT: expected stock or generated",
        )),
    }
}

// The native row pipeline cache retains this pipeline for the process lifetime.
struct RowPipeline<T = usize> {
    pipeline: OnceLock<T>,
    build: Mutex<()>,
}

impl<T: Copy> RowPipeline<T> {
    const fn new() -> Self {
        Self {
            pipeline: OnceLock::new(),
            build: Mutex::new(()),
        }
    }

    fn get_or_build(&self, build: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(&pipeline) = self.pipeline.get() {
            return Ok(pipeline);
        }
        let _guard = self.build.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&pipeline) = self.pipeline.get() {
            return Ok(pipeline);
        }
        let pipeline = build()?;
        assert!(self.pipeline.set(pipeline).is_ok());
        Ok(pipeline)
    }
}

fn cached_row_pipeline(
    slot: &RowPipeline,
    stock: impl FnOnce() -> *mut c_void,
    name: &std::ffi::CStr,
    source: impl FnOnce() -> Result<std::ffi::CString>,
) -> Result<*mut c_void> {
    #[cfg(all(test, tensil_cubecl))]
    if STOCK_COPY.get() {
        return Ok(stock());
    }
    if !cfg!(tensil_cubecl) {
        return Ok(stock());
    }
    slot.generated(name, source)
}

impl RowPipeline {
    fn generated(
        &self,
        name: &std::ffi::CStr,
        source: impl FnOnce() -> Result<std::ffi::CString>,
    ) -> Result<*mut c_void> {
        let pipeline = self.get_or_build(|| {
            let pipeline = build_row_pipeline(name, &source()?)?;
            Ok(pipeline.as_ptr() as usize)
        })?;
        Ok(pipeline as *mut c_void)
    }
}

#[cfg(all(test, tensil_cubecl))]
#[test]
fn concurrent_cold_prepares_lower_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let slot = RowPipeline::new();
    let start = std::sync::Barrier::new(4);
    let builds = AtomicUsize::new(0);
    let prepare = || {
        start.wait();
        cached_row_pipeline(&slot, std::ptr::null_mut, c"copy_view", || {
            builds.fetch_add(1, Ordering::Relaxed);
            view::source(4)
        })
        .unwrap() as usize
    };
    std::thread::scope(|scope| {
        let workers = [(); 4].map(|_| scope.spawn(prepare));
        let pipelines = workers.map(|worker| worker.join().unwrap());
        assert_ne!(pipelines[0], 0);
        assert_eq!(pipelines, [pipelines[0]; 4]);
    });
    assert_eq!(builds.load(Ordering::Relaxed), 1);
}

#[repr(C)]
pub(super) struct AppendPlan(NonNull<c_void>, Option<NonNull<c_void>>);

impl AppendPlan {
    pub(super) fn new(columns: usize) -> Result<Self> {
        static BUILT: RowPipeline = RowPipeline::new();
        let stock = || unsafe { tensil_metal_append_pipeline() };
        let source = || copy::source(0);
        let pipeline = NonNull::new(cached_row_pipeline(&BUILT, stock, c"append_f32", source)?)
            .ok_or(Error::Device("could not prepare Metal append"))?;
        let decode = if columns == 256 && !cfg!(tensil_cubecl) && m2_10_core() {
            match std::env::var_os("TENSIL_M2_APPEND") {
                Some(v) if v == "stock" => None,
                Some(_) => return Err(Error::Unsupported("TENSIL_M2_APPEND: expected stock")),
                None => optional_twin(&BUILT, c"append_f32", source),
            }
        } else {
            None
        };
        Ok(Self(pipeline, decode))
    }
}

#[repr(C)]
pub(super) struct ViewPlan {
    pipeline: NonNull<c_void>,
    // Run only for the layouts in m2ViewLayout.
    m2: *mut c_void,
    element_bytes: u32,
    rope_only: bool,
}

impl ViewPlan {
    pub(super) fn new(element_bytes: u32) -> Result<Self> {
        if !matches!(element_bytes, 1 | 2 | 4) {
            return Err(Error::Invalid("invalid Metal view element size"));
        }
        static BUILT: [RowPipeline; 5] = [const { RowPipeline::new() }; 5];
        let stock = || unsafe { tensil_metal_view_pipeline() };
        let pipeline = NonNull::new(cached_row_pipeline(
            &BUILT[element_bytes as usize],
            stock,
            c"copy_view",
            || view::source(element_bytes),
        )?)
        .ok_or(Error::Device("could not prepare Metal view"))?;
        let mode = if cfg!(tensil_cubecl) {
            ViewMode::Stock
        } else {
            m2_view_mode()?
        };
        let m2 = if mode != ViewMode::Stock && element_bytes == 4 {
            qualified_row(c"copy_view", || view::source(4), m2_10_core())?
        } else {
            None
        };
        Ok(Self {
            pipeline,
            m2: m2.map_or(std::ptr::null_mut(), NonNull::as_ptr),
            element_bytes,
            rope_only: mode == ViewMode::Rope,
        })
    }
}

// Mirrors backend.mm's MatmulPlan: primary pipeline, optional decode twin, tiled dispatch.
#[repr(C)]
pub(super) struct MatmulPlan(NonNull<c_void>, Option<NonNull<c_void>>, bool);

fn optional_twin(
    slot: &RowPipeline,
    name: &'static std::ffi::CStr,
    source: impl FnOnce() -> Result<std::ffi::CString>,
) -> Option<NonNull<c_void>> {
    #[cfg(test)]
    let slot = if FAIL_SOURCE.get() == Some(name) {
        &RowPipeline::new()
    } else {
        slot
    };
    slot.generated(name, || {
        optional_source(name, source())?.ok_or(Error::Device("no generated source"))
    })
    .inspect_err(|_| unsafe { tensil_metal_note_fallback(name.as_ptr()) })
    .ok()
    .and_then(NonNull::new)
}

impl MatmulPlan {
    // `fixed` gives the sizes of a matmul that has the same sizes on every run.
    pub(super) fn new(fixed: Option<&crate::rows::RunSize>) -> Result<Self> {
        let stock_only = cfg!(tensil_cubecl) || m2_matmul_stock()?;
        let decode_rows = !cfg!(tensil_cubecl) && m2_decode_rows()?;
        if !stock_only && fixed.is_some_and(measured_matmul) {
            if let Some(pipeline) =
                qualified_row(c"matmul_tiled", || view::source(5), m2_10_core())?
            {
                return Ok(Self(pipeline, None, true));
            }
        }
        static BUILT: RowPipeline = RowPipeline::new();
        let decode = if !stock_only && decode_rows {
            optional_twin(&BUILT, c"matmul_dense", || view::source(0))
        } else {
            None
        };
        let stock = || unsafe { tensil_metal_matmul_pipeline() };
        NonNull::new(cached_row_pipeline(&BUILT, stock, c"matmul_dense", || {
            view::source(0)
        })?)
        .map(|pipeline| Self(pipeline, decode, false))
        .ok_or(Error::Device("could not prepare Metal matmul"))
    }
}

pub(super) struct PointPlan(NonNull<c_void>);

#[cfg(test)]
thread_local!(static POINTWISE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

pub(super) fn measured_binary(
    spec: crate::pointwise::PointSpec,
    last: usize,
    binds: impl Fn(usize) -> bool,
) -> Result<Option<(usize, [u32; 3])>> {
    let m5 = m5_40_core();
    let (slot, rows) = match (spec.op, spec.width, spec.br, spec.bc, last) {
        (64, 1, 1, 0, 1536) if m5 => (0, [1536, 786432, 0]),
        (64, 1, 1, 0, 1536) => (0, [1536, 49152, 786432]),
        (64, 256, 0, 1, 256) if !m5 => (1, [1, 0, 0]),
        (64, 1536, 0, 1, 1536) => (2, [1, 0, 0]),
        (66, 1, 1, 0, 8960) => (3, [286720, 0, 0]),
        (66, 1536, 0, 1, 1536) => (4, [1, 32, 0]),
        _ => return Ok(None),
    };
    if !rows.iter().any(|&r| r != 0 && binds(r as usize)) {
        return Ok(None);
    }
    static M2: OnceLock<Option<bool>> = OnceLock::new();
    static M5: OnceLock<Option<bool>> = OnceLock::new();
    let setting = if m5 {
        *M5.get_or_init(|| std::env::var_os("TENSIL_M5_POINTWISE").map(|v| v == "stock"))
    } else {
        *M2.get_or_init(|| std::env::var_os("TENSIL_M2_POINTWISE").map(|v| v == "stock"))
    };
    #[cfg(test)]
    let setting = POINTWISE.get().or(setting);
    match setting {
        Some(false) if m5 => Err(Error::Unsupported("TENSIL_M5_POINTWISE: expected stock")),
        Some(false) => Err(Error::Unsupported("TENSIL_M2_POINTWISE: expected stock")),
        Some(true) => Ok(None),
        None => Ok((m5 || m2_10_core()).then(|| (slot, rows.map(|r| r * spec.width)))),
    }
}

impl PointPlan {
    pub(super) fn new(
        spec: crate::pointwise::PointSpec,
        source: Option<std::ffi::CString>,
        m2_exp: bool,
        e1: bool,
        residual: bool,
        binary: Option<(usize, [u32; 3])>,
    ) -> Result<Self> {
        #[cfg(all(test, tensil_cubecl))]
        let source = source.filter(|_| !STOCK_COPY.get());
        static E1: [RowPipeline; 5] = [const { RowPipeline::new() }; 5];
        let e1 = [0, 43, 44, 65, 67]
            .iter()
            .position(|&op| e1 && op == spec.op);
        let generated = match (&source, e1) {
            (Some(_), _) => None,
            (None, Some(slot)) => cached_twin(&E1[slot], c"pointwise", || point::source(spec.op))?,
            (None, None) => qualified_row(c"pointwise", || point::source(spec.op), m2_exp)?,
        };
        static M2: [RowPipeline; 6] = [const { RowPipeline::new() }; 6];
        let mut m2 = None;
        if let Some(slot) = [0, 3, 43, 44, 65, 67].iter().position(|&op| op == spec.op) {
            if generated.is_none() && !m2_exp && m2_default("TENSIL_M2_GENERIC_POINT")? {
                m2 = optional_twin(&M2[slot], c"pointwise", || point::source(spec.op));
            }
        }
        let (binary, counts) = if residual {
            let mut counts = binary.map_or([0; 3], |(_, counts)| counts);
            counts[2] = 32 * 1536;
            (residual_pipeline(spec)?, counts)
        } else if let Some((slot, counts)) = binary {
            static BUILT: [RowPipeline; 5] = [const { RowPipeline::new() }; 5];
            let pipeline = optional_twin(&BUILT[slot], c"broadcast_add", || {
                crate::broadcast_binary::source(spec, crate::broadcast_binary::Target::Metal)
            });
            (pipeline, counts)
        } else {
            (None, [0; 3])
        };
        let plan = NonNull::new(unsafe {
            tensil_metal_point_prepare(
                &spec,
                source.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                generated.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                binary.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                counts.as_ptr(),
                m2.map_or(std::ptr::null_mut(), NonNull::as_ptr),
            )
        })
        .map(Self)
        .ok_or(Error::Device("could not prepare Metal pointwise operation"))?;
        #[cfg(test)]
        if let Some(pipeline) = generated {
            unsafe extern "C" {
                fn tensil_metal_point_pipeline(plan: *const c_void) -> *mut c_void;
            }
            assert_eq!(
                unsafe { tensil_metal_point_pipeline(plan.0.as_ptr()) },
                pipeline.as_ptr()
            );
            #[cfg(not(tensil_cubecl))]
            M2_ROW_INSTALLED.set(true);
        }
        Ok(plan)
    }
}

// Every eligible site has the same layout, so they can share one pipeline.
fn residual_pipeline(spec: crate::pointwise::PointSpec) -> Result<Option<NonNull<c_void>>> {
    static BUILT: RowPipeline = RowPipeline::new();
    let name = c"broadcast_add";
    let pipeline = BUILT.get_or_build(|| {
        let source = crate::broadcast_binary::source(spec, crate::broadcast_binary::Target::Metal);
        Ok(match optional_source(name, source)? {
            Some(source) => unsafe {
                tensil_metal_generated_pipeline(source.as_ptr(), name.as_ptr()) as usize
            },
            None => 0,
        })
    })?;
    if pipeline == 0 {
        unsafe { tensil_metal_note_fallback(name.as_ptr()) };
    }
    Ok(NonNull::new(pipeline as *mut c_void))
}

impl Drop for PointPlan {
    fn drop(&mut self) {
        unsafe { tensil_metal_point_drop(self.0.as_ptr()) }
    }
}

#[repr(C)]
struct RmsKernels {
    single: bool,
    staged: bool,
    ordered: bool,
}

pub(super) struct ScanPlan(NonNull<c_void>);

const RANK_MIN: u32 = 8;

impl ScanPlan {
    fn prepare(
        generated: Option<NonNull<c_void>>,
        error: &'static str,
        make: impl FnOnce(*mut c_void) -> *mut c_void,
    ) -> Result<Self> {
        let plan = NonNull::new(make(
            generated.map_or(std::ptr::null_mut(), NonNull::as_ptr),
        ))
        .map(Self)
        .ok_or(Error::Device(error))?;
        #[cfg(test)]
        if let Some(pipeline) = generated {
            unsafe extern "C" {
                fn tensil_metal_scan_pipeline(plan: *const c_void) -> *mut c_void;
            }
            assert_eq!(
                unsafe { tensil_metal_scan_pipeline(plan.0.as_ptr()) },
                pipeline.as_ptr()
            );
            #[cfg(not(tensil_cubecl))]
            M2_ROW_INSTALLED.set(true);
        }
        Ok(plan)
    }

    pub(super) fn new(width: u32, op: crate::Scan, reverse: bool, inclusive: bool) -> Result<Self> {
        static BUILT: [RowPipeline; 5] = [const { RowPipeline::new() }; 5];
        let op = op.opcode();
        let generated = NonNull::new(cached_row_pipeline(
            &BUILT[op as usize],
            std::ptr::null_mut,
            c"scan_rows",
            || scan::source(op),
        )?);
        Self::prepare(
            generated,
            "could not prepare Metal row scan",
            |pipeline| unsafe {
                tensil_metal_scan_prepare(width, op, reverse.into(), inclusive.into(), pipeline)
            },
        )
    }

    pub(super) fn reduce(width: u32, op: u32, m2_sum: bool, e1: bool, keys: bool) -> Result<Self> {
        static E1: [RowPipeline; 14] = [const { RowPipeline::new() }; 14];
        let generated = match E1.get(op as usize).filter(|_| e1) {
            Some(slot) => cached_twin(slot, c"reduce_rows", || reduce::source(op))?,
            None => qualified_row(c"reduce_rows", || reduce::source(op), m2_sum)?,
        };
        let decode = if !cfg!(tensil_cubecl)
            && keys
            && matches!(op, 0 | 3)
            && m2_decode_rows()?
            && generated.is_none()
        {
            optional_twin(&E1[op as usize], c"reduce_rows", || reduce::source(op))
        } else {
            None
        };
        Self::prepare(
            generated,
            "could not prepare Metal row reduction",
            |pipeline| unsafe {
                tensil_metal_reduce_prepare(
                    width,
                    op,
                    pipeline,
                    decode.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                )
            },
        )
    }

    pub(super) fn argsort(width: u32, descending: bool) -> Result<Self> {
        use argsort::Sort;
        static BUILT: [RowPipeline; 3] = [const { RowPipeline::new() }; 3];
        let (sort, padded) = match width {
            ..=32 => (Sort::Rank, 0),
            33..=1024 => (Sort::Bitonic, width.next_power_of_two()),
            _ => (Sort::Heap, 0),
        };
        let slot = &BUILT[sort as usize];
        let source = || argsort::source(sort);
        let default = !cfg!(tensil_cubecl) && (RANK_MIN..=1024).contains(&width) && m2_defaults();
        let generated = if width < RANK_MIN {
            None
        } else if default {
            #[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
            let cold = RowPipeline::new();
            #[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
            let slot = if tensil_metal_test_m2_failing() {
                &cold
            } else {
                slot
            };
            slot.generated(c"argsort_rows", source)
                .ok()
                .and_then(NonNull::new)
        } else {
            NonNull::new(cached_row_pipeline(
                slot,
                std::ptr::null_mut,
                c"argsort_rows",
                source,
            )?)
        };
        let requested = default || generated.is_some();
        let generated = generated.filter(|p| {
            padded == 0 || unsafe { tensil_metal_max_threads(p.as_ptr()) >= padded as usize / 2 }
        });
        if requested && generated.is_none() {
            unsafe { tensil_metal_note_fallback(c"argsort_rows".as_ptr()) };
        }
        Self::prepare(
            generated,
            "could not prepare Metal row ordering",
            |pipeline| unsafe {
                tensil_metal_argsort_prepare(width, descending.into(), pipeline, padded)
            },
        )
    }

    pub(super) fn normalize(
        width: u32,
        group_width: u32,
        kind: u32,
        eps: f32,
        one_row: bool,
    ) -> Result<Self> {
        #[cfg(not(tensil_cubecl))]
        if std::env::var_os("TENSIL_PREFILL_RMS").is_some_and(|v| v == "lanes") && !m2_defaults() {
            return Err(Error::Unsupported(
                "TENSIL_PREFILL_RMS=lanes without cubecl",
            ));
        }
        #[cfg(not(tensil_cubecl))]
        if std::env::var_os("TENSIL_PREFILL_32_ONLY").is_some() {
            return Err(Error::Unsupported("TENSIL_PREFILL_32_ONLY without cubecl"));
        }
        #[cfg(tensil_cubecl)]
        if tensil_metal_prefill_32_only() && !mpp_allowed() {
            return Err(Error::Unsupported(
                "TENSIL_PREFILL_32_ONLY needs the generated MPP kernels",
            ));
        }
        let rms = kind == 0 && width == 1536 && group_width == width;
        #[cfg(test)]
        let stock = STOCK_RMS.get();
        #[cfg(not(test))]
        let stock = false;
        let generated = if stock {
            None
        } else {
            qualified_row(c"normalize_rows", || normalize::source(kind), rms)?
        };
        let plan = Self::prepare(
            generated,
            "could not prepare Metal row normalization",
            |pipeline| unsafe {
                tensil_metal_norm_prepare(width, group_width, kind, eps, pipeline)
            },
        )?;
        if !rms || stock {
            return Ok(plan);
        }
        let handle = plan.0.as_ptr();
        let kernels = unsafe { tensil_metal_rms_kernels(handle) };
        if !cfg!(tensil_cubecl) && !m2_defaults() {
            if !one_row
                || !kernels.single
                || kernels.staged
                || !tensil_metal_m5_max()
                || tensil_metal_gpu_cores() != 40
            {
                return Ok(plan);
            }
            match std::env::var_os("TENSIL_M5_RMS_SINGLE") {
                Some(v) if v == "stock" => return Ok(plan),
                Some(_) => return Err(Error::Unsupported("TENSIL_M5_RMS_SINGLE: expected stock")),
                None => {}
            }
        }
        let lanes = lanes_rms() && (kernels.ordered || m2_defaults());
        // TENSIL_PREFILL_32_ONLY keeps rms_ordered and runs lanes at 32 rows only.
        #[cfg(tensil_cubecl)]
        let lanes = if kernels.ordered {
            let install = |lanes| {
                let name = if lanes { c"rms_lanes" } else { c"rms_ordered" };
                let source = norm::source(false, false, lanes)?;
                if !unsafe {
                    tensil_metal_install_rms_ordered(handle, source.as_ptr(), name.as_ptr())
                } {
                    return Err(Error::Device("could not prepare Metal RMSNorm"));
                }
                Ok(())
            };
            let only32 = lanes && tensil_metal_prefill_32_only();
            if !lanes || only32 {
                install(false)?;
            }
            if only32 {
                install(true)?;
            }
            lanes && !only32
        } else {
            lanes
        };
        if lanes && !unsafe { tensil_metal_use_rms_ordered(handle, lanes_pipeline()?) } {
            return Err(Error::Device("could not prepare Metal RMSNorm"));
        }
        if kernels.single {
            static SINGLE: RowPipeline = RowPipeline::new();
            let pipeline = if kernels.staged {
                #[cfg(not(tensil_cubecl))]
                return Ok(plan);
                #[cfg(tensil_cubecl)]
                {
                    static STAGED: RowPipeline = RowPipeline::new();
                    STAGED.generated(c"rms_single_staged", norm::staged_source)?
                }
            } else {
                let source = || norm::source(true, false, false);
                if cfg!(tensil_cubecl) {
                    SINGLE.generated(c"rms_single", source)?
                } else if let Some(pipeline) = optional_twin(&SINGLE, c"rms_single", source) {
                    pipeline.as_ptr()
                } else {
                    return Ok(plan);
                }
            };
            if !unsafe { tensil_metal_use_rms_single(handle, pipeline) } {
                if cfg!(tensil_cubecl) {
                    return Err(Error::Device("could not prepare one-row Metal RMSNorm"));
                }
                unsafe { tensil_metal_note_fallback(c"rms_single".as_ptr()) };
            }
        }
        Ok(plan)
    }

    pub(super) fn unique(width: u32, capacity: u32, fill: f32, count: bool) -> Result<Self> {
        let generated = generated_row(c"unique_rows", || unique::source(count))?;
        Self::prepare(
            generated,
            "could not prepare Metal row unique",
            |pipeline| unsafe {
                tensil_metal_unique_prepare(width, capacity, fill, count.into(), pipeline)
            },
        )
    }
}

impl Drop for ScanPlan {
    fn drop(&mut self) {
        unsafe { tensil_metal_scan_drop(self.0.as_ptr()) }
    }
}

pub(super) struct IndexPlan(NonNull<c_void>);

impl IndexPlan {
    pub(super) fn new(spec: crate::rows::IndexSpec) -> Result<Self> {
        let generated = generated_row(c"index_rows", || index::source(spec.op, spec.size))?;
        let plan = NonNull::new(unsafe {
            tensil_metal_index_prepare(
                &spec,
                generated.map_or(std::ptr::null_mut(), NonNull::as_ptr),
            )
        })
        .map(Self)
        .ok_or(Error::Device("could not prepare Metal row indexing"))?;
        #[cfg(test)]
        if let Some(pipeline) = generated {
            unsafe extern "C" {
                fn tensil_metal_index_pipeline(plan: *const c_void) -> *mut c_void;
            }
            assert_eq!(
                unsafe { tensil_metal_index_pipeline(plan.0.as_ptr()) },
                pipeline.as_ptr()
            );
        }
        Ok(plan)
    }
}

impl Drop for IndexPlan {
    fn drop(&mut self) {
        unsafe { tensil_metal_index_drop(self.0.as_ptr()) }
    }
}

pub(super) struct BankPlan(NonNull<c_void>);

impl BankPlan {
    pub(super) fn new(weights: &[Linear], spec: crate::rows::BankSpec) -> Result<Self> {
        if weights.is_empty() || weights.len() != spec.experts as usize {
            return Err(Error::Invalid("invalid Metal weight bank size"));
        }
        let mx = matches!(weights[0].0.host, Weights::Mx(_));
        let parts = weights
            .iter()
            .map(|w| {
                if w.widths() != (spec.inputs as usize, spec.outputs as usize) {
                    return Err(Error::Invalid("invalid Metal weight bank dimensions"));
                }
                match &w.0.host {
                    Weights::Dense { data, .. } if !mx => {
                        let bytes = unsafe {
                            slice::from_raw_parts(
                                data.as_ptr().cast(),
                                size_of_val(data.as_slice()),
                            )
                        };
                        Ok((bytes, &[][..]))
                    }
                    Weights::Mx(w) if mx => {
                        if !w.0.scales.iter().all(|s| (2..=252).contains(s)) {
                            return Err(Error::Unsupported(
                                "Metal requires MXFP4 scales in 2..=252",
                            ));
                        }
                        Ok((w.0.codes.as_slice(), w.0.scales.as_slice()))
                    }
                    _ => Err(Error::Unsupported(
                        "Metal weight bank requires homogeneous FP32 or MXFP4",
                    )),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let (weight_len, scale_len) = (parts[0].0.len(), parts[0].1.len());
        let bytes = weight_len
            .checked_mul(parts.len())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Error::Invalid("Metal weight bank too large"))?;
        let mut packed = Buffer::<u8>::new(bytes)?;
        let mut scales = mx
            .then(|| Buffer::<u8>::new(scale_len * parts.len()))
            .transpose()?;
        for (i, (data, scale)) in parts.into_iter().enumerate() {
            packed.as_mut_slice()[i * weight_len..][..weight_len].copy_from_slice(data);
            if let Some(scales) = &mut scales {
                scales.as_mut_slice()[i * scale_len..][..scale_len].copy_from_slice(scale);
            }
        }
        let scales = scales
            .as_ref()
            .map_or(std::ptr::null_mut(), |s| s.handle().as_ptr());
        let generated = generated_row(c"project_indexed", || bank::source(mx, spec.checked != 0))?;
        let plan = NonNull::new(unsafe {
            tensil_metal_bank_prepare(
                &spec,
                packed.handle().as_ptr(),
                scales,
                generated.map_or(std::ptr::null_mut(), NonNull::as_ptr),
            )
        })
        .map(Self)
        .ok_or(Error::Device("could not prepare Metal indexed projection"))?;
        #[cfg(test)]
        if let Some(pipeline) = generated {
            unsafe extern "C" {
                fn tensil_metal_bank_pipeline(plan: *const c_void) -> *mut c_void;
            }
            assert_eq!(
                unsafe { tensil_metal_bank_pipeline(plan.0.as_ptr()) },
                pipeline.as_ptr()
            );
        }
        Ok(plan)
    }
}

impl Drop for BankPlan {
    fn drop(&mut self) {
        unsafe { tensil_metal_bank_drop(self.0.as_ptr()) }
    }
}

pub(super) struct Batch {
    descriptors: Vec<StageDesc>,
    _stages: Vec<(Stage, u32, u32)>,
    constant_handles: Vec<NonNull<c_void>>,
    _constants: Vec<Buffer<u8>>,
    prefill: Vec<Prefill>,
    prefill_pipeline: Option<NonNull<c_void>>,
    decode_attention: Option<NonNull<c_void>>,
    flash_f32: Option<NonNull<c_void>>,
    attn_f32: Option<NonNull<c_void>>,
    fp16x2: Option<NonNull<c_void>>,
    decode_split: bool,
    split_pipelines: Option<NonNull<c_void>>,
    post_qkv: Option<NonNull<c_void>>,
    post_qkv_p512_lanes: u32,
    rms_gain: Option<NonNull<c_void>>,
    gate_up: Option<GateUp>,
    joined: Vec<Joined>,
    bf16_residual: Vec<usize>,
    bf16_scratch: (Vec<usize>, Vec<usize>),
    p512_swiglu: SwiGlu,
    // The limb set chosen at prepare, stock or generated; None when the plan does not run the limbs.
    limbs: Option<NonNull<c_void>>,
    // The generated V-tag pair chosen at prepare; None where the plan has no taggable append or stock serves.
    v_tags: Option<NonNull<c_void>>,
    bf16: Option<NonNull<Bf16Stages>>,
    splitk_bytes: usize,
}

// SAFETY: Descriptors point to owned plans or cached immutable pipelines. Batch exposes only
// read-only encoding. Command buffers retain their resources until completion.
unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

impl Batch {
    #[cfg(test)]
    pub(crate) fn single_point_generated(&self) -> Option<bool> {
        unsafe extern "C" {
            fn tensil_metal_point_generated(plan: *const c_void) -> bool;
        }
        match self._stages.as_slice() {
            [(Stage::Point(p), _, _)] => {
                Some(unsafe { tensil_metal_point_generated(p.0.as_ptr()) })
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new<'a>(
        stages: Vec<(Stage, u32, u32)>,
        data: impl Iterator<Item = &'a [u8]>,
        prefill: Vec<Prefill>,
        gate_up: Option<GateUp>,
        joined: Vec<Joined>,
        bf16_residual: Vec<usize>,
        bf16_scratch: (Vec<usize>, Vec<usize>),
        post_bias: Vec<(usize, u32)>,
        rms_gain: Vec<usize>,
        residual: Vec<(usize, u32)>,
        p512_swiglu: SwiGlu,
        bf16: bool,
        v_tags: bool,
        splitk_bytes: usize,
    ) -> Result<Self> {
        let bf16 = if bf16 { bf16_stages()? } else { None };
        let attn_f32 = if prefill.is_empty() || bf16.is_some() {
            None
        } else {
            attn_f32()?
        };
        let prefill_pipeline = if prefill.is_empty() {
            None
        } else {
            prefill_pipeline()?
        };
        let limbs = if p512_swiglu.uses_limbs() {
            let generated = limb_pipelines()?;
            let pointers = generated.map(|g| g.map(NonNull::as_ptr));
            let set = unsafe {
                tensil_metal_mlp_set(pointers.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()))
            };
            if set.is_null() && generated.is_some() {
                return Err(Error::Device(
                    "could not prepare the generated Metal P512 limbs",
                ));
            }
            NonNull::new(set.cast_mut())
        } else {
            None
        };
        let fp16x2 = if p512_swiglu.fp16x2 {
            fp16x2_kernels()?
        } else {
            None
        };
        let flash_f32 = if prefill.is_empty() || bf16.is_some() {
            None
        } else {
            flash_f32_pipeline()?
        };
        let decode_attention = if prefill.iter().any(|p| p.heads == 2 && p.groups == 6) {
            decode_pipeline(bf16.is_some())?
        } else {
            None
        };
        let decode_split = !prefill.is_empty() && tensil_metal_decode_split();
        let split_pipelines = if decode_split {
            split_pipelines()?
        } else {
            None
        };
        let constants = data
            .map(|bytes| {
                let mut buffer = Buffer::new(bytes.len())?;
                buffer.as_mut_slice().copy_from_slice(bytes);
                Ok(buffer)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut descriptors = stages
            .iter()
            .map(|(stage, src, dst)| {
                let (plan, kind, param) = match stage {
                    Stage::Copy(plan, width) => (plan.0, 0, *width),
                    Stage::Projection(plan) => (plan.handle, 1, 0),
                    Stage::Point(plan) => (plan.0, 2, 0),
                    Stage::Scan(plan) => (plan.0, 3, 0),
                    Stage::Index(plan) => (plan.0, 4, 0),
                    Stage::Indexed(plan) => (plan.0, 5, 0),
                    Stage::View(plan) => (NonNull::from(plan).cast(), 6, plan.element_bytes),
                    Stage::Matmul(plan, rhs) => (
                        NonNull::from(plan).cast(),
                        if plan.2 { 13 } else { 7 },
                        *rhs,
                    ),
                    Stage::Concat(plan, bytes) => (NonNull::from(plan).cast(), 9, *bytes),
                    Stage::Conv2d(plan, rhs) => (NonNull::from(plan).cast(), 10, *rhs),
                    Stage::Embedding(plan, _weights) => (NonNull::from(plan).cast(), 11, 0),
                    Stage::RelativeBias => {
                        let source = crate::relative_bias::source()?;
                        let pipeline = unsafe {
                            tensil_metal_generated_pipeline(
                                source.as_ptr(),
                                c"gather_relative_bias".as_ptr(),
                            )
                        };
                        (
                            NonNull::new(pipeline)
                                .ok_or(Error::Device("could not prepare Metal relative bias"))?,
                            12,
                            0,
                        )
                    }
                    Stage::Append(plan) => (NonNull::from(plan).cast(), 8, 0),
                };
                Ok(StageDesc {
                    plan,
                    kind,
                    param,
                    src: *src,
                    dst: *dst,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let post_qkv = if post_bias.is_empty() {
            None
        } else {
            NonNull::new(post_qkv_pipeline(bf16.is_some()))
        };
        let post_qkv_p512_lanes = post_qkv.map_or(0, |_| tensil_metal_post_qkv_p512_lanes());
        // The graph probes only availability.
        #[cfg(not(tensil_cubecl))]
        let post_qkv = if post_qkv.is_some() && bf16.is_none() && m5_40_core() && m5_post_qkv()? {
            static BUILT: RowPipeline = RowPipeline::new();
            optional_twin(&BUILT, c"post_qkv", qkv::source)
                .filter(|pipeline| {
                    let fits = unsafe { tensil_metal_max_threads(pipeline.as_ptr()) } >= 256;
                    if !fits {
                        unsafe { tensil_metal_note_fallback(c"post_qkv".as_ptr()) };
                    }
                    fits
                })
                .or(post_qkv)
        } else {
            post_qkv
        };
        #[cfg(all(test, not(tensil_cubecl)))]
        qkv_race::LANES.set(post_qkv_p512_lanes);
        #[cfg(all(test, tensil_cubecl))]
        let post_qkv_p512_lanes = if QKV_REFERENCE.get() == Some(QkvReference::OneSimdgroup) {
            0
        } else {
            post_qkv_p512_lanes
        };
        let v_tags = if v_tags && prefill_pipeline.is_some() && post_qkv.is_some() {
            v_tag_pipelines()?
        } else {
            None
        };
        for (first, skip) in post_bias {
            descriptors[first].param = skip;
        }
        let rms_gain_pipeline = if rms_gain.is_empty() || bf16.is_some() {
            None
        } else if lanes_rms()
            && !(cfg!(tensil_cubecl) && std::env::var_os("TENSIL_PREFILL_RMS").is_some())
        {
            Some(
                NonNull::new(lanes_gain_pipeline()?)
                    .ok_or(Error::Device("could not prepare Metal RMSNorm with gain"))?,
            )
        } else {
            let stock = NonNull::new(tensil_metal_rms_gain_pipeline());
            #[cfg(all(test, tensil_cubecl))]
            let generated = !STOCK_RMS.get();
            #[cfg(all(not(test), tensil_cubecl))]
            let generated = true;
            #[cfg(tensil_cubecl)]
            let stock = match stock {
                Some(_) if generated => {
                    static BUILT: [RowPipeline; 2] = [const { RowPipeline::new() }; 2];
                    let lanes = lanes_rms() && !tensil_metal_prefill_32_only();
                    let name = if lanes {
                        c"rms_lanes_gain"
                    } else {
                        c"rms_ordered_gain"
                    };
                    let pipeline = cached_row_pipeline(
                        &BUILT[lanes as usize],
                        std::ptr::null_mut,
                        name,
                        || norm::source(false, true, lanes),
                    )?;
                    Some(
                        NonNull::new(pipeline)
                            .ok_or(Error::Device("could not prepare Metal RMSNorm with gain"))?,
                    )
                }
                stock => stock,
            };
            stock
        };
        for (projection, side) in residual {
            descriptors[projection].param = side;
        }
        if rms_gain_pipeline.is_some() || bf16.is_some() {
            for first in rms_gain {
                descriptors[first].param = 1;
            }
        }
        Ok(Self {
            descriptors,
            _stages: stages,
            constant_handles: constants.iter().map(Buffer::handle).collect(),
            _constants: constants,
            prefill,
            prefill_pipeline,
            decode_attention,
            flash_f32,
            attn_f32,
            fp16x2,
            decode_split,
            split_pipelines,
            post_qkv,
            post_qkv_p512_lanes,
            rms_gain: rms_gain_pipeline,
            gate_up,
            joined,
            bf16_residual,
            bf16_scratch,
            p512_swiglu,
            limbs,
            v_tags,
            bf16,
            splitk_bytes,
        })
    }

    // SAFETY: Every index must name a live buffer of the required format and size.
    // Args and constants are read-only, outputs and scratch are exclusive, and no stage may alias a read with its destination.
    // Op 14 requires proven in-range indices.
    // Embeddings and indexed projections require an error word unless their IDs are proven in range.
    // Copy counts must fit u32. A view's rank is at most 16; its shape and strides must
    // map its live output elements to in-bounds source elements.
    // Matmul has rank 2..=16 and rows = product(shape[..rank]); its two stride lists, the right
    // one from `rhs_offset`, must address valid FP32 inputs for every output coordinate and contraction index.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run<const N: usize, const O: usize>(
        &self,
        ws: &mut Workspace,
        lookup_inputs: Option<&[(usize, usize, usize)]>,
        submit: bool,
        outputs: &[Binding<'_>; O],
        appends: [bool; O],
        scratch: &[NonNull<c_void>],
        sizes: &[crate::rows::StageRun],
        args: &[Binding<'_>; N],
    ) -> Result<()> {
        let shared = ws.2.clone();
        for &(_, usage, _) in args {
            usage.bind(Some(&shared), true)?;
        }
        for ((_, usage, _), reads) in outputs.iter().zip(appends) {
            usage.bind(Some(&shared), reads)?;
        }
        if sizes.len() != self.descriptors.len() {
            return Err(Error::Invalid("wrong Metal stage size count"));
        }
        let mut pending = shared.lock().unwrap();
        let submit = submit
            && lookup_inputs.is_some_and(|lookups| {
                lookups.iter().all(|&(stage, input, vocab)| {
                    let (_, usage, data) = args[input];
                    if !usage.idle_after_bind(&shared, &pending) {
                        return false;
                    }
                    // A direct embedding input has one u32 per live row and no pending writer.
                    let ids = unsafe {
                        slice::from_raw_parts(data.cast::<u32>(), sizes[stage].size.rows as usize)
                    };
                    ids.iter().all(|&id| (id as usize) < vocab)
                })
            });
        pending.check(!submit, O)?;
        let idle = pending.is_idle();
        let (queue, mut error_word) = ws.batch_parts(!matches!(lookup_inputs, Some([])))?;
        if self.descriptors.is_empty() {
            return Ok(());
        }
        if let Some(word) = error_word.as_mut().filter(|_| !submit) {
            word.as_mut_slice()[0] = 0;
        }
        let index_error = error_word
            .as_ref()
            .map_or(std::ptr::null_mut(), |word| word.handle().as_ptr());
        let mut command = std::ptr::null_mut();
        if unsafe {
            tensil_metal_run_stages(
                queue.as_ptr(),
                self.descriptors.as_ptr(),
                self.descriptors.len(),
                outputs.map(|b| b.0).as_ptr(),
                outputs.len(),
                scratch.as_ptr(),
                sizes.as_ptr(),
                args.map(|b| b.0).as_ptr(),
                args.len(),
                self.constant_handles.as_ptr(),
                self.constant_handles.len(),
                index_error,
                self.prefill.as_ptr(),
                self.prefill.len(),
                self.prefill_pipeline
                    .map_or(std::ptr::null_mut(), NonNull::as_ptr),
                self.v_tags
                    .map_or(std::ptr::null(), |p| p.as_ptr().cast_const()),
                self.decode_attention
                    .map_or(std::ptr::null_mut(), NonNull::as_ptr),
                self.flash_f32.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                self.attn_f32.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                self.post_qkv.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                self.post_qkv_p512_lanes,
                self.rms_gain.map_or(std::ptr::null_mut(), NonNull::as_ptr),
                self.gate_up
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                self.joined.as_ptr(),
                self.joined.len(),
                self.bf16_residual.as_ptr(),
                self.bf16_residual.len(),
                self.bf16_scratch.0.as_ptr(),
                self.bf16_scratch.0.len(),
                self.bf16_scratch.1.as_ptr(),
                self.bf16_scratch.1.len(),
                self.p512_swiglu.stages.as_ptr(),
                self.p512_swiglu.stages.len(),
                self.p512_swiglu
                    .strict
                    .map_or(std::ptr::null(), |p| p.as_ptr().cast_const()),
                self.limbs
                    .map_or(std::ptr::null(), |p| p.as_ptr().cast_const()),
                self.p512_swiglu.fp16x2,
                self.fp16x2
                    .map_or(std::ptr::null(), |p| p.as_ptr().cast_const()),
                self.bf16
                    .map_or(std::ptr::null(), |p| p.as_ptr().cast_const()),
                if submit {
                    &mut command
                } else {
                    std::ptr::null_mut()
                },
                idle,
            )
        } {
            if submit {
                pending.record(&shared, command, &args.map(|b| b.1), &outputs.map(|b| b.1));
            } else {
                for (_, usage, _) in outputs {
                    usage.reset();
                }
            }
            if !submit && error_word.is_some_and(|word| word.as_slice()[0] != 0) {
                return Err(crate::rows::CHECKED_INDEX_ERROR);
            }
            Ok(())
        } else {
            Err(Error::Device("Metal stage dispatch failed"))
        }
    }
}

pub(super) struct Expert {
    up: Plan,
    down: Plan,
    steps: NonNull<c_void>,
}

// SAFETY: The steps belong to this plan; run waits before returning.
unsafe impl Send for Expert {}

impl Expert {
    pub(super) fn new(
        up: &Linear,
        down: &Linear,
        b1: &[f32],
        b2: &[f32],
        rows: &std::ops::RangeInclusive<usize>,
    ) -> Result<Self> {
        let up = Plan::new(up, rows, false, false)?;
        let down = Plan::new(down, rows, false, false)?;
        let generated = expert_pipelines()?;
        let steps = NonNull::new(unsafe {
            tensil_metal_expert_steps(
                b1.as_ptr(),
                b2.as_ptr(),
                up.handle.as_ptr(),
                down.handle.as_ptr(),
                *rows.end() as u32,
                generated.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            )
        })
        .ok_or(Error::Device("could not prepare Metal expert"))?;
        Ok(Self { up, down, steps })
    }
    pub(super) fn run(
        &mut self,
        ws: &mut Workspace,
        scratch: &[NonNull<c_void>],
        x: &Buffer,
        out: &mut Buffer,
        n: u32,
    ) -> Result<()> {
        ws.2.lock().unwrap().check(true, 0)?;
        x.usage.host(true)?;
        out.usage.host(false)?;
        let done = unsafe {
            tensil_metal_run_expert(
                self.up.handle.as_ptr(),
                self.down.handle.as_ptr(),
                self.steps.as_ptr(),
                ws.0.as_ptr(),
                scratch[0].as_ptr(),
                scratch[1].as_ptr(),
                x.handle.as_ptr(),
                out.handle.as_ptr(),
                n,
            )
        };
        if done {
            out.usage.reset();
            Ok(())
        } else {
            Err(Error::Device("Metal expert dispatch failed"))
        }
    }
}

pub(crate) fn bf16_route(reset: bool) -> String {
    let mut out = vec![0; 32768];
    let len = unsafe { tensil_metal_route(out.as_mut_ptr(), out.len(), reset) };
    assert!(len <= out.len(), "Metal route needs {len} bytes");
    out.truncate(len);
    String::from_utf8(out).unwrap()
}

impl Drop for Expert {
    fn drop(&mut self) {
        unsafe { tensil_metal_drop_steps(self.steps.as_ptr()) }
    }
}

unsafe extern "C" {
    fn tensil_metal_attention_prepare(
        q_heads: u32,
        kv_heads: u32,
        dim: u32,
        window: u32,
        max_rows: u32,
        scale: f32,
        sinks: *const f32,
        online: bool,
        generated: *const *const std::ffi::c_char,
    ) -> *mut c_void;
    fn tensil_metal_attention_run(
        plan: *mut c_void,
        rows: u32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
    ) -> bool;
    fn tensil_metal_attention_reset(plan: *mut c_void);
    fn tensil_metal_attention_drop(plan: *mut c_void);
}

fn expert_pipelines() -> Result<Option<[*mut c_void; 2]>> {
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated {
        static BUILT: RowPipeline<[usize; 2]> = RowPipeline::new();
        let pipelines = BUILT.get_or_build(|| {
            let mut pipelines = [0; 2];
            for (i, name) in [c"activate", c"add_bias"].into_iter().enumerate() {
                let source = mlp::steps_source(i as u32)?;
                let pipeline = build_row_pipeline(name, &source)
                    .map_err(|_| Error::Device("could not prepare Metal expert"))?;
                pipelines[i] = pipeline.as_ptr() as usize;
            }
            Ok(pipelines)
        })?;
        return Ok(Some(pipelines.map(|p| p as *mut c_void)));
    }
    Ok(None)
}

const SHARED_WINDOW: u32 = 128;

// The selected attention kernel and commit_kv; None keeps stock.
fn window_sources(_online: bool) -> Result<Option<[std::ffi::CString; 2]>> {
    #[cfg(all(test, tensil_cubecl))]
    let generated = !STOCK_COPY.get();
    #[cfg(all(not(test), tensil_cubecl))]
    let generated = true;
    #[cfg(tensil_cubecl)]
    if generated {
        return Ok(Some([
            window::source(u32::from(_online))?,
            window::source(2)?,
        ]));
    }
    Ok(None)
}

pub(super) struct Attention(NonNull<c_void>);

// SAFETY: The plan is uniquely owned, and each run waits for all GPU access before returning.
unsafe impl Send for Attention {}
// SAFETY: Shared references cannot access the native plan.
unsafe impl Sync for Attention {}

impl Attention {
    pub(super) fn new(shape: [usize; 5], sinks: &[f32]) -> Result<Self> {
        let [Ok(q_heads), Ok(kv_heads), Ok(dim), Ok(window), Ok(max_rows)] =
            shape.map(u32::try_from)
        else {
            return Err(Error::Invalid("attention shape exceeds Metal limits"));
        };
        let scale = (dim as f32).sqrt().recip();
        let sinks = if sinks.is_empty() {
            std::ptr::null()
        } else {
            sinks.as_ptr()
        };
        let online = window > SHARED_WINDOW;
        let sources = window_sources(online)?;
        let pointers = sources.as_ref().map(|s| s.each_ref().map(|s| s.as_ptr()));
        let generated = pointers.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
        let plan = unsafe {
            tensil_metal_attention_prepare(
                q_heads, kv_heads, dim, window, max_rows, scale, sinks, online, generated,
            )
        };
        NonNull::new(plan)
            .map(Self)
            .ok_or(Error::Device("could not prepare Metal attention"))
    }

    pub(super) fn run(
        &mut self,
        rows: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let done = unsafe {
            tensil_metal_attention_run(
                self.0.as_ptr(),
                rows as u32,
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if done {
            Ok(())
        } else {
            Err(Error::Device(
                "Metal attention dispatch failed; reset before reuse",
            ))
        }
    }

    pub(super) fn reset(&mut self) {
        unsafe { tensil_metal_attention_reset(self.0.as_ptr()) }
    }
}

impl Drop for Attention {
    fn drop(&mut self) {
        unsafe { tensil_metal_attention_drop(self.0.as_ptr()) }
    }
}

// Held by tests that read the process-wide dispatch counters, which `bf16_route(true)` resets.
#[cfg(test)]
pub(crate) static COUNTERS: Mutex<()> = Mutex::new(());

// CubeCL parity tests dispatch kernels without taking COUNTERS, so exact route checks need their own process.
#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
fn ran_in_isolation(test: &str) -> bool {
    const CHILD: &str = "TENSIL_TEST_ROUTE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return false;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("test result: ok. 1 passed;"),
        "{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    true
}

#[cfg(test)]
thread_local!(static STOCK_RMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
#[cfg(test)]
thread_local!(pub(crate) static M2_DEFAULTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

// Makes the plain Kh install loop treat every generated kernel as failed to build.
#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(pub(crate) static KH_INSTALL_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(static EXPAND16_INSTALL_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
unsafe extern "C" {
    safe fn tensil_metal_test_m2_fail(fail: bool) -> bool;
    safe fn tensil_metal_test_m2_failing() -> bool;
}

#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
mod m2;

#[cfg(all(test, tensil_metal_test_hooks, tensil_cubecl))]
#[test]
#[ignore = "requires a fresh process with cold pipeline caches"]
fn optional_kernel_fallbacks() -> Result<()> {
    unsafe extern "C" {
        safe fn tensil_metal_test_optional_fail(fail: bool);
    }
    assert!(!tensil_metal_post_qkv_any().is_null());
    tensil_metal_test_optional_fail(true);
    ScanPlan::argsort(7, false)?;
    assert!(bf16_route(true).contains("\"implementation_fallbacks\":{}"));
    assert!(GateUp::new(0, 1)?.is_none());
    assert!(post_qkv_pipeline(true).is_null());
    ScanPlan::argsort(33, false)?;
    tensil_metal_test_optional_fail(false);
    assert!(GateUp::new(0, 1)?.is_some());
    assert!(!post_qkv_pipeline(true).is_null());
    ScanPlan::argsort(33, false)?;
    for reset in [true, false] {
        let route = bf16_route(reset);
        assert!(
            route.contains(
                r#""implementation_fallbacks":{"argsort_rows":1,"gate_up_direct":1,"post_qkv":1}"#
            ),
            "{route}"
        );
    }
    Ok(())
}

// Needs Apple7 and a GPU that passes the base M2 prefill check.
#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
#[test]
fn m2_projection_dispatch_matches_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" {
        fn tensil_metal_test_tile_dispatch() -> u32;
    }
    // Without Apple7 there is no tile to install or fail. Written past libtest's capture so the skip shows.
    if !tensil_metal_apple7() {
        use std::io::Write;
        let line = b"test m2_projection_dispatch_matches_stock: skipped without Apple7\n";
        std::io::stdout().write_all(line).unwrap();
        return Ok(());
    }
    let device = Device::Metal;
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.;
    let fallbacks = || {
        let route = device.bf16_route(true).unwrap();
        let (_, counts) = route.split_once("\"implementation_fallbacks\":{").unwrap();
        counts.split_once('}').unwrap().0.to_owned()
    };
    let x = Input::new((Dim::dynamic(1..=513)?, 1536))?;
    let mut input = x.reserve(device)?;
    for width in [1536, 8960] {
        let weights = 0..width * 1536;
        let layer = if width == 1536 {
            Linear::dense([width, 1536], weights.map(|i| sample(i + 7) / 3.).collect())?
        } else {
            Linear::dense_bf16(
                [width, 1536],
                weights
                    .map(|i| ((sample(i) / 16.).to_bits() >> 16) as u16)
                    .collect(),
            )?
        };
        let mut plans = Vec::new();
        for (enabled, fail) in [(false, false), (true, false), (true, true)] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).project(&layer)?);
            let before = fallbacks();
            set_m2(Some(enabled));
            tensil_metal_test_m2_fail(fail);
            let plan = outputs.prepare(&mut ws);
            let prefill = tensil_metal_m2_prefill();
            tensil_metal_test_m2_fail(false);
            set_m2(None);
            assert!(
                !enabled || prefill,
                "the base M2 prefill check failed on this GPU"
            );
            assert_eq!(fallbacks() != before, fail, "{width}");
            plans.push((plan?, ws, y, enabled && !fail, prefill));
        }
        for n in [1, 31, 32, 33, 511, 512, 513] {
            input.fill([n, 1536], |i| sample(i + i / 1536))?;
            let mut stock = Vec::new();
            let mut stock_route = 0;
            for (plan, ws, y, installed, prefill) in &mut plans {
                let mut out = y.reserve(device)?;
                device.bf16_route(true);
                plan.run(ws, [x.bind(&input)], [y.bind(&mut out)])?;
                // The prefill default runs the 1536 → 8960 call on mlp_k64 at 32 rows and expand16 at 512.
                let mlp = *prefill && width == 8960 && (n == 32 || n == 512);
                if mlp {
                    let kernel = if n == 32 { "mlp_k64" } else { "expand16" };
                    let route = m2::route();
                    assert_eq!(m2::mlp(&route, kernel), 1, "{route}");
                    assert!(
                        route.contains(&format!(
                            "\"implementations\":{{\"kernel:{kernel}\":[0,1]}}"
                        )) && route.contains("\"missing_implementation\":0"),
                        "{route}"
                    );
                }
                let route = unsafe { tensil_metal_test_tile_dispatch() };
                let bits = out.read()?.iter().map(|v| v.to_bits());
                if stock.is_empty() {
                    assert_ne!(route, 2);
                    stock_route = route;
                    stock.extend(bits);
                } else {
                    let generated = *installed && (n == 512 || (width == 1536 && n == 32));
                    assert_eq!(
                        route,
                        if mlp {
                            0
                        } else if generated {
                            2
                        } else {
                            stock_route
                        },
                        "{n}x{width}"
                    );
                    assert!(bits.eq(stock.iter().copied()), "{n}x{width}");
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(static M2_ROW_INSTALLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(all(test, not(tensil_cubecl)))]
#[test]
fn generated_sum_and_exp_match_the_stock_kernels() -> Result<()> {
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Dim, Input, Outputs, RowInput, RowProgram, Tensor};
    let device = Device::Metal;
    for (op, width, eligible) in [
        ("sum", 4096.into(), true),
        ("sum", 4095.into(), false),
        ("sum", Dim::dynamic(1..=4096)?, false),
        ("max", 4096.into(), false),
        ("exp", 1536.into(), true),
        ("exp", 1537.into(), false),
        ("exp", 3072.into(), false),
        ("exp", Dim::dynamic(1..=1536)?, false),
        ("neg", 1536.into(), false),
    ] {
        let x = Input::new((Dim::dynamic(1..=512)?, width))?;
        let t = Tensor::input(&x);
        let result = match op {
            "sum" => t.sum(1)?,
            "max" => t.max(1)?,
            "exp" => t.exp(),
            "neg" => t.neg(),
            _ => unreachable!(),
        };
        let mut plans = Vec::new();
        for enabled in [false, true] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&result);
            M2_ROW_INSTALLED.set(false);
            set_m2(Some(enabled));
            let plan = outputs.prepare(&mut ws);
            set_m2(None);
            plans.push((plan?, ws, y));
            assert_eq!(
                M2_ROW_INSTALLED.get(),
                enabled && eligible,
                "{op} {width:?}"
            );
        }
        if !eligible {
            continue;
        }
        let mut input = x.reserve(device)?;
        let w = width.max();
        for n in [1, 7, if op == "sum" { 64 } else { 512 }] {
            input.fill([n, w], |i| match i {
                i if i == w => f32::INFINITY,
                i if i == 2 * w => f32::NEG_INFINITY,
                i if i == 3 * w => f32::NAN,
                0 => -0.,
                1 => 1e-40,
                2..=7 => [-104., -103.9, -87.34, -87.33, 88.72, 88.73][i - 2],
                _ => ((i * 2654435761 % 4093) as f32 - 2046.) / 513.,
            })?;
            let mut bits = Vec::new();
            for (plan, ws, y) in &mut plans {
                let mut out = y.reserve(device)?;
                plan.run(ws, [x.bind(&input)], [y.bind(&mut out)])?;
                bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            for (i, (a, b)) in bits[0].iter().zip(&bits[1]).enumerate() {
                assert_eq!(a, b, "{op} {n} rows, element {i}");
            }
        }
    }
    let slot = RowInput::matrix(1..=1, 4096)?;
    let sum = RowProgram::new(&slot)?.reduce(crate::Reduce::Sum);
    let mut input = device.reserve_io(4096)?;
    // This row sums to 0 in order, 1 pairwise and 2 backwards.
    input.fill(4096, |i| match i {
        0 => 16777216.,
        1 | 2 => 1.,
        3 => -16777216.,
        _ => 0.,
    })?;
    for enabled in [false, true] {
        let mut ws = device.workspace()?;
        M2_ROW_INSTALLED.set(false);
        set_m2(Some(enabled));
        let plan = sum.prepare(&mut ws, usize::MAX);
        set_m2(None);
        let mut out = device.reserve_io(1)?;
        plan?.run_into(&mut ws, &input, &mut out)?;
        assert_eq!(M2_ROW_INSTALLED.get(), enabled);
        assert_eq!(out.read()?[0].to_bits(), 0f32.to_bits());
    }
    Ok(())
}

// Multi-row 1536-wide RMSNorm against the stock kernel the route picks: normalize_rows, or rms_ordered
// under TENSIL_PREFILL_RMS=ordered or a route that has it by default. Run it on a route with Apple7
// families, such as TENSIL_METAL_ROUTE=m1, so the stock ordered kernel is available; on m5max the 512-row
// gained cases run rms_ordered_gain. Without `cubecl`, the generated arm forces the default on whatever
// GPU runs it; a route or switch that picks rms_ordered or rms_single_staged keeps that stock kernel.
#[cfg(test)]
#[test]
fn generated_rms_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    // Lanes, by switch or default, replaces rms_ordered; rms_lanes_matches_rms_single covers it.
    if lanes_rms() {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let route = std::env::var("TENSIL_METAL_ROUTE").unwrap_or_default();
    let stock_ordered = std::env::var_os("TENSIL_PREFILL_RMS").is_some()
        || route
            .split('+')
            .any(|p| ["m5max", "m1max", "capability"].contains(&p));
    let counter = |route: &str, name: &str| {
        let name = format!("\"{name}\":");
        let at = route.find(&name).expect(&name) + name.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 512.;
    // "floor" rows sit below sqrt(eps), so eps and the mean square both reach the denominator.
    let kinds = [
        "ordinary",
        "tiny",
        "subnormal",
        "large",
        "zero",
        "+inf",
        "-inf",
        "nan",
        "floor",
        "spike",
    ];
    let gain: Vec<f32> = (0..1536).map(|i| 0.5 + (i % 5) as f32 / 4.).collect();
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut input = x.reserve(device)?;
    // One-row runs start at each kind. The NaN and the spike, whose square overflows unless the row is
    // scaled for it, sit in the last of the staged kernel's 16 simdgroups.
    let ones =
        (0..kinds.len()).flat_map(|first| [(1, false, 1e-6f32, first), (1, false, 1e-40, first)]);
    for (n, gained, eps, first) in ones.chain([
        (2, false, 1e-6, 0),
        (9, false, 1e-6, 0),
        (9, false, 1e-40, 0),
        (32, false, 1e-6, 0),
        (32, false, 1e-40, 0),
        (512, true, 1e-6, 0),
        (512, true, 1e-40, 0),
    ]) {
        input.fill([n, 1536], |i| {
            let (r, i) = (i / 1536, i % 1536);
            match kinds[(r + first) % kinds.len()] {
                "floor" => sample(i + r) * f32::sqrt(eps) * (0.02 + r as f32 / 300.),
                "tiny" => sample(i) * 1e-30,
                "subnormal" => sample(i) * 1e-40,
                "large" => sample(i) * 1e30,
                "zero" => 0.,
                "+inf" if i == 700 => f32::INFINITY,
                "-inf" if i == 3 => f32::NEG_INFINITY,
                "nan" if i == 1535 => f32::NAN,
                "spike" if i == 1535 => 3e30,
                _ => sample(i + r),
            }
        })?;
        let mut bits = Vec::new();
        for (stock, fail) in [(true, false), (false, false), (false, true)] {
            if fail && (cfg!(tensil_cubecl) || std::env::var_os("TENSIL_DECODE_RMS").is_some()) {
                continue;
            }
            STOCK_RMS.set(stock);
            set_m2(Some(!stock));
            // #265's defaults only, without the prefill default's lanes RMSNorm.
            LANES_RMS.set(Some(false));
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let normed = Tensor::input(&x).rms_norm(1, eps)?;
            let y = outputs.request(&if gained {
                (&normed * &Tensor::constant_owned([1536], gain.clone())?)?
            } else {
                normed
            });
            let plan = if fail {
                let name = if n == 1 && tensil_metal_apple7() {
                    c"rms_single"
                } else {
                    c"normalize_rows"
                };
                fail_source(name, || outputs.prepare(&mut ws))
            } else {
                outputs.prepare(&mut ws)
            };
            STOCK_RMS.set(false);
            set_m2(None);
            LANES_RMS.set(None);
            let plan = plan?;
            let mut out = y.reserve(device)?;
            device.bf16_route(true);
            plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
            let route = device.bf16_route(true).unwrap();
            let runs = counter(&route, "rms_ordered_dispatches");
            // Fused RMS gain does not increment generated_rms_dispatches.
            if !gained {
                let runs = counter(&route, "generated_rms_dispatches");
                let staged = std::env::var_os("TENSIL_DECODE_RMS").is_some();
                let kept = !cfg!(tensil_cubecl) && if n > 1 { stock_ordered } else { staged };
                assert_eq!(
                    runs,
                    usize::from(!stock && !fail && !kept),
                    "{n} rows, eps {eps}, stock {stock}: {route}"
                );
            }
            let want = usize::from(n > 1 && stock_ordered);
            // Without Apple7 no one-row kernel is prepared.
            if n == 1 && !route.contains("\"decode_rms_fn\":null") {
                let kernel = match std::env::var_os("TENSIL_DECODE_RMS") {
                    Some(_) => "rms_single_staged",
                    None => "rms_single",
                };
                let want = format!("\"decode_rms_fn\":\"{kernel}\"");
                assert!(route.contains(&want), "{eps}: {route}");
            }
            assert_eq!(runs, want, "{n} rows, eps {eps}, stock {stock} route");
            bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            if fail {
                assert!(bits[0] == bits[2], "{n} rows, eps {eps}: fallback bits");
            }
        }
        for (r, (a, b)) in bits[0].chunks(1536).zip(bits[1].chunks(1536)).enumerate() {
            let at = a.iter().zip(b).position(|(a, b)| a != b);
            let got = at.map(|j| (j, f32::from_bits(a[j]), f32::from_bits(b[j])));
            assert_eq!(
                got,
                None,
                "{n} rows, eps {eps}, row {r} ({}) bits: (index, stock, generated)",
                kinds[(r + first) % kinds.len()]
            );
        }
    }
    // One-row runs take rms_single, whose per-lane compensated sums differ from a fused `x*x - c` on
    // about 2% of these rows, so the sweep catches a contracted accumulate.
    let mut plans = Vec::new();
    for stock in [true, false] {
        STOCK_RMS.set(stock);
        set_m2(Some(!stock));
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).rms_norm(1, 1e-6)?);
        let plan = outputs.prepare(&mut ws);
        STOCK_RMS.set(false);
        set_m2(None);
        plans.push((plan?, ws, y));
    }
    let mut seed = 0x9e3779b97f4a7c15u64;
    for t in 0..400 {
        let scale = [1.0f32, 1e-4, 1e-3, 3e-4][t % 4];
        input.fill([1, 1536], |_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * scale * (1.0 + (seed % 7) as f32)
        })?;
        let mut bits = Vec::new();
        for (plan, ws, y) in plans.iter_mut() {
            let mut out = y.reserve(device)?;
            plan.run(ws, [x.bind(&input)], [y.bind(&mut out)])?;
            bits.push(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        let at = bits[0].iter().zip(&bits[1]).position(|(a, b)| a != b);
        assert_eq!(at, None, "one-row sweep {t} bits");
    }
    Ok(())
}

// Under TENSIL_PREFILL_RMS=lanes, every row of a multi-row 1536-wide RMSNorm, with and without gain,
// against the one-row rms_single of that row alone, bit for bit, on the generated_rms rows. Run it on a
// route with Apple7 families, such as TENSIL_METAL_ROUTE=m1.
#[cfg(test)]
#[test]
fn rms_lanes_matches_rms_single() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    if !lanes_rms() {
        use std::io::Write;
        std::io::stdout()
            .write_all(b"test metal::rms_lanes_matches_rms_single: skipped without lanes\n")
            .unwrap();
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 512.;
    let row = |r: usize, i: usize, eps: f32| match r % 11 {
        0 => sample(i + r) * f32::sqrt(eps) * (0.02 + r as f32 / 300.),
        1 => sample(i) * 1e-30,
        2 => sample(i) * 1e-40,
        3 => sample(i) * 1e30,
        4 => 0.,
        5 if i == 700 => f32::INFINITY,
        6 if i == 3 => f32::NEG_INFINITY,
        7 if i == 1535 => f32::NAN,
        // Normal values that scaling puts below the normal range beside the row's largest.
        8 => sample(i) * if i.is_multiple_of(7) { 1e-20 } else { 1e20 },
        // Values from 2^127 up, which scale by 2^-127, a subnormal.
        9 => sample(i) * 8e37,
        _ => sample(i + r) * (1. + (r % 13) as f32),
    };
    let gain: Vec<f32> = (0..1536).map(|i| 0.5 + (i % 5) as f32 / 4.).collect();
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut input = x.reserve(device)?;
    for (n, gained, eps) in [
        (11, false, 1e-6f32),
        (32, false, 1e-40),
        (512, true, 1e-6),
        (512, true, 1e-40),
    ] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let normed = Tensor::input(&x).rms_norm(1, eps)?;
        let y = outputs.request(&if gained {
            (&normed * &Tensor::constant_owned([1536], gain.clone())?)?
        } else {
            normed
        });
        let plan = outputs.prepare(&mut ws)?;
        let mut out = y.reserve(device)?;
        input.fill([n, 1536], |i| row(i / 1536, i % 1536, eps))?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
        let route = device.bf16_route(true).unwrap();
        assert!(
            !route.contains("\"rms_ordered_dispatches\":0,"),
            "{n} rows: {route}"
        );
        let rows: Vec<u32> = out.read()?.iter().map(|v| v.to_bits()).collect();
        for r in 0..n {
            input.fill([1, 1536], |i| row(r, i, eps))?;
            plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
            let want: Vec<u32> = out.read()?.iter().map(|v| v.to_bits()).collect();
            let at = rows[r * 1536..][..1536]
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b);
            assert_eq!(at, None, "{n} rows, eps {eps}, row {r}");
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local!(static LANES_RMS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

// Plans prepared without and with TENSIL_PREFILL_RMS=lanes, alternating in one process, each keep their
// own kernel: every lanes run matches rms_single row by row, and the ordered runs match each other but
// not the lanes run. Run it with TENSIL_PREFILL_RMS=ordered on a route with Apple7 families, such as
// TENSIL_METAL_ROUTE=m1.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn rms_variants_prepare_in_either_order() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    const ROWS: usize = 128;
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut seed = 0x9e3779b97f4a7c15u64;
    let values: Vec<f32> = (0..ROWS * 1536)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * (1. + (i / 1536 % 7) as f32)
        })
        .collect();
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut input = x.reserve(device)?;
    let mut runs = Vec::new();
    for lanes in [false, true, false, true] {
        LANES_RMS.set(Some(lanes));
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).rms_norm(1, 1e-6)?);
        let plan = outputs.prepare(&mut ws);
        LANES_RMS.set(None);
        let plan = plan?;
        let mut out = y.reserve(device)?;
        input.fill([ROWS, 1536], |i| values[i])?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
        if device
            .bf16_route(true)
            .unwrap()
            .contains("\"rms_ordered_dispatches\":0,")
        {
            return Ok(());
        }
        let bits: Vec<u32> = out.read()?.iter().map(|v| v.to_bits()).collect();
        let mut single = Vec::new();
        if lanes {
            for r in 0..ROWS {
                input.fill([1, 1536], |i| values[r * 1536 + i])?;
                plan.run(&mut ws, [x.bind(&input)], [y.bind(&mut out)])?;
                single.extend(out.read()?.iter().map(|v| v.to_bits()));
            }
            let at = bits.iter().zip(&single).position(|(a, b)| a != b);
            assert_eq!(at, None, "lanes plan {} against rms_single", runs.len());
        }
        runs.push(bits);
    }
    assert_eq!(runs[0], runs[2], "ordered plans");
    assert_ne!(runs[0], runs[1], "ordered and lanes plans");
    Ok(())
}

#[cfg(all(test, tensil_cubecl))]
thread_local!(static STOCK_EMBEDDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

// Every weight format on random bytes, so NaN payloads, extreme scales and codes that straddle bytes
// all appear. 45 ids leave the last 32-id block of interleaved 4-bit rows partial.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_embedding_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, MxFp4, NvFp4, Outputs, PackedInt, Tensor};
    let device = Device::Metal;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut bytes = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 32) as u8
            })
            .collect()
    };
    let vocab = 45;
    let floats = |b: Vec<u8>| -> Vec<f32> {
        b.chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let halves = |b: Vec<u8>| -> Vec<u16> {
        b.chunks(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let mut tables = vec![
        Linear::dense([vocab, 37], floats(bytes(vocab * 37 * 4)))?,
        Linear::dense_bf16([vocab, 37], halves(bytes(vocab * 37 * 2)))?,
        MxFp4::from_parts(
            [vocab, 64],
            bytes(vocab * 32),
            bytes(vocab * 2).iter().map(|s| 2 + s % 251).collect(),
        )?
        .into(),
        NvFp4::from_parts(
            [vocab, 64],
            bytes(vocab * 32),
            bytes(vocab * 4).iter().map(|s| s % 0x7f).collect(),
            0.375,
        )?
        .into(),
    ];
    for bits in 2u8..=8 {
        let stride = (37 * usize::from(bits)).div_ceil(8);
        let scales = bytes(vocab * 3)
            .chunks(3)
            .map(|b| f32::from_bits(0x3c00_0000 | u32::from_le_bytes([b[0], b[1], b[2] & 0x7f, 0])))
            .collect();
        tables
            .push(PackedInt::from_parts([vocab, 37], bits, bytes(vocab * stride), scales)?.into());
    }
    let input = Input::new([Dim::dynamic(1..=64)?])?;
    let mut src = input.reserve(device)?;
    let ids: Vec<u32> = (0..64).map(|i| (i * 7 + 44) % vocab as u32).collect();
    for table in &tables {
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_EMBEDDING.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let rows = outputs.request(&Tensor::input(&input).embedding(table)?);
            let plan = outputs.prepare(&mut ws);
            STOCK_EMBEDDING.set(false);
            let plan = plan?;
            let mut out = rows.reserve(device)?;
            let mut results = Vec::new();
            for ids in [&ids[..], &[3, 45], &[u32::MAX]] {
                src.fill([ids.len()], |i| ids[i])?;
                results.push(
                    match plan.run(&mut ws, [input.bind(&src)], [rows.bind(&mut out)]) {
                        Ok(()) => Ok(out.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                        Err(e) => Err(e),
                    },
                );
            }
            runs.push(results);
        }
        assert_eq!(runs[0], runs[1], "format {}", table.encoded_parts().0);
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl))]
#[derive(Clone, Copy, PartialEq)]
enum QkvReference {
    Stock,
    Separate,
    OneSimdgroup,
}

#[cfg(all(test, tensil_cubecl))]
thread_local! {
    static QKV_REFERENCE: std::cell::Cell<Option<QkvReference>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local!(static UNTAGGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

// Q/K/V bias, RoPE and append, run by post_qkv, against the stock kernel. Run it where post_qkv serves FP32
// prefill, such as TENSIL_METAL_ROUTE=m1 TENSIL_POST_QKV=prefill; elsewhere both runs take the unfused
// stages, as on M1 Max, or the pipeline is absent and it checks nothing. Zero
// rotation entries make -0 products, which stock's `0 + m*a` turns into +0.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_post_qkv_matches_the_stock_kernel() -> Result<()> {
    check_post_qkv(QkvReference::Stock)
}

#[cfg(all(test, tensil_cubecl))]
#[test]
#[ignore = "requires the M5 Max route"]
fn post_qkv_matches_separate_bias_rope_and_append() -> Result<()> {
    check_post_qkv(QkvReference::Separate)
}

#[cfg(all(test, tensil_cubecl))]
#[test]
#[ignore = "requires the M5 Max route"]
fn post_qkv_256_matches_one_simdgroup() -> Result<()> {
    assert_eq!(tensil_metal_post_qkv_p512_lanes(), 256);
    check_post_qkv(QkvReference::OneSimdgroup)
}

#[cfg(all(test, tensil_cubecl))]
fn check_post_qkv(control: QkvReference) -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    const IN: usize = 64;
    const D: usize = 128;
    if tensil_metal_post_qkv_pipeline().is_null() {
        assert!(control == QkvReference::Stock);
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut random = |n: usize, zeros: bool| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.;
                if zeros && seed.is_multiple_of(5) {
                    0.
                } else {
                    v
                }
            })
            .collect()
    };
    let width = 2 * D;
    let (wk, bk, wv, bv) = (
        random(width * IN, false),
        random(width, false),
        random(width * IN, false),
        random(width, false),
    );
    let tokens = Dim::dynamic(1..=512)?;
    let keys = Dim::dynamic(1..=1024)?;
    let slot = Input::new((tokens, IN))?;
    let rot_slot = Input::new((tokens, 1, D / 2, 2, 2))?;
    let inputs: Vec<_> = [32, 512]
        .map(|n| (n, random(n * IN, false), random(n * D * 2, true)))
        .into();
    let mut runs = Vec::new();
    for reference in [Some(control), None] {
        let x = Tensor::input(&slot);
        let project = |w: &[f32], b: &[f32]| -> Result<Tensor<2>> {
            let p = x.project(&Linear::dense([width, IN], w.to_vec())?)?;
            &p + &Tensor::constant_owned([width], b.to_vec())?
        };
        let pairs = project(&wk, &bk)?
            .reshape((tokens, 2, 2, D / 2, 1))?
            .permute([0, 1, 3, 2, 4])?;
        let k = Tensor::input(&rot_slot)
            .matmul(&pairs)?
            .permute([0, 1, 3, 2, 4])?
            .reshape((tokens, width))?;
        let mut outputs = Outputs::new();
        let (_, key) = k.append_rows(keys, &mut outputs)?;
        let (_, value) = project(&wv, &bv)?.append_rows(keys, &mut outputs)?;
        let mut ws = device.workspace()?;
        QKV_REFERENCE.set(reference);
        let plan = outputs.prepare(&mut ws);
        QKV_REFERENCE.set(None);
        let plan = plan?;
        let (mut kc, mut vc) = (key.reserve(device)?, value.reserve(device)?);
        let (mut xb, mut rb) = (slot.reserve(device)?, rot_slot.reserve(device)?);
        device.bf16_route(true);
        for (n, xs, rot) in &inputs {
            let n = *n;
            xb.fill([n, IN], |i| xs[i])?;
            rb.fill([n, 1, D / 2, 2, 2], |i| rot[i])?;
            plan.run(
                &mut ws,
                (slot.bind(&xb), rot_slot.bind(&rb)),
                [key.bind(&mut kc), value.bind(&mut vc)],
            )?;
        }
        let route = device.bf16_route(true).unwrap();
        let fused = route.contains("\"post_qkv_dispatches\":4,");
        if control != QkvReference::Stock || std::env::var_os("TENSIL_POST_QKV").is_some() {
            assert_eq!(fused, reference != Some(QkvReference::Separate), "{route}");
        }
        assert!(
            fused || route.contains("\"post_qkv_dispatches\":0,"),
            "{route}"
        );
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        runs.push((bits(kc.read()?), bits(vc.read()?), fused));
    }
    let at = runs[0].0.iter().zip(&runs[1].0).position(|(a, b)| a != b);
    assert_eq!(at, None, "K bits");
    assert_eq!(runs[0].1, runs[1].1, "V bits");
    assert_eq!(
        runs[0].2,
        runs[1].2 && control != QkvReference::Separate,
        "post_qkv dispatches"
    );
    Ok(())
}

#[cfg(all(test, tensil_cubecl))]
unsafe extern "C" {
    safe fn tensil_metal_test_rope_qkv_off(off: bool);
}

// Q, K and V projections of one input, each with its bias, RoPE on Q and K and the K/V appends, through the
// RoPE GEMM against the joined GEMM and stock post_qkv it replaces, bit for bit. Run it with
// TENSIL_FP32_GEMM=mma TENSIL_POST_QKV=prefill on a route with Apple7 families, such as m1; without both
// switches neither path runs and it checks nothing.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn rope_qkv_matches_post_qkv() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    const IN: usize = 1536;
    if std::env::var_os("TENSIL_FP32_GEMM").is_none()
        || std::env::var_os("TENSIL_POST_QKV").is_none()
    {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut random = |n: usize, zeros: bool| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.;
                if zeros && seed.is_multiple_of(5) {
                    0.
                } else {
                    v
                }
            })
            .collect()
    };
    let widths = [1536, 256, 256];
    let weights: Vec<_> = widths
        .iter()
        .map(|&w| {
            let bits = random(w * IN, false)
                .iter()
                .map(|v| ((v / 64.).to_bits() >> 16) as u16)
                .collect::<Vec<_>>();
            (bits, random(w, false))
        })
        .collect();
    let tokens = Dim::dynamic(1..=512)?;
    let keys = Dim::dynamic(1..=1024)?;
    let slot = Input::new((tokens, IN))?;
    let rot_slot = Input::new((tokens, 1, 64, 2, 2))?;
    let inputs: Vec<_> = [32, 512]
        .map(|n| (n, random(n * IN, false), random(n * 256, true)))
        .into();
    let mut runs = Vec::new();
    // Built in Q, K, V order, then K, V, Q, then Q, V, K as Qwen2.5's layers schedule them.
    let orders = ["qkv", "kvq", "qvk"];
    for (order, off) in orders.iter().flat_map(|o| [(o, true), (o, false)]) {
        tensil_metal_test_rope_qkv_off(off);
        // x comes from a kernel, as the model's RMSNorm output does, so its slot is free for reuse
        // once the last projection has read it.
        let x = (&Tensor::input(&slot) + &Tensor::input(&slot))?;
        let project = |k: usize| -> Result<Tensor<2>> {
            let (bits, bias) = &weights[k];
            let p = x.project(&Linear::dense_bf16([widths[k], IN], bits.clone())?)?;
            &p + &Tensor::constant_owned([widths[k]], bias.clone())?
        };
        let rope = |t: Tensor<2>, heads: usize| -> Result<Tensor<2>> {
            let pairs = t
                .reshape((tokens, heads, 2, 64, 1))?
                .permute([0, 1, 3, 2, 4])?;
            Tensor::input(&rot_slot)
                .matmul(&pairs)?
                .permute([0, 1, 3, 2, 4])?
                .reshape((tokens, heads * 128))
        };
        // As in the model, Q and K's rows feed later kernels, so they sit in scratch.
        let mut outputs = Outputs::new();
        let (mut q, mut k, mut key, mut value) = (None, None, None, None);
        for part in order.chars() {
            match part {
                'q' => q = Some(rope(project(0)?, 12)?),
                'k' => {
                    let (rows, cache) = rope(project(1)?, 2)?.append_rows(keys, &mut outputs)?;
                    (k, key) = (Some(rows), Some(cache));
                }
                _ => value = Some(project(2)?.append_rows(keys, &mut outputs)?.1),
            }
        }
        let (q, k) = (q.unwrap(), k.unwrap());
        let (q, k) = (outputs.request(&(&q + &q)?), outputs.request(&(&k + &k)?));
        let [key, value] = [key, value].map(Option::unwrap);
        let mut ws = device.workspace()?;
        let plan = outputs.prepare(&mut ws)?;
        let (mut qc, mut kr, mut kc, mut vc) = (
            q.reserve(device)?,
            k.reserve(device)?,
            key.reserve(device)?,
            value.reserve(device)?,
        );
        let (mut xb, mut rb) = (slot.reserve(device)?, rot_slot.reserve(device)?);
        let mut bits = Vec::new();
        device.bf16_route(true);
        for (n, xs, rot) in &inputs {
            let n = *n;
            xb.fill([n, IN], |i| xs[i])?;
            rb.fill([n, 1, 64, 2, 2], |i| rot[i])?;
            plan.run(
                &mut ws,
                (slot.bind(&xb), rot_slot.bind(&rb)),
                [
                    q.bind(&mut qc),
                    k.bind(&mut kr),
                    key.bind(&mut kc),
                    value.bind(&mut vc),
                ],
            )?;
            bits.push(qc.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            bits.push(kr.read()?.iter().map(|v| v.to_bits()).collect());
        }
        let route = device.bf16_route(true).unwrap();
        // The 32-row run takes split tiles, which keep the joined GEMM and post_qkv.
        let want = if off {
            "\"rope_qkv_dispatches\":0,"
        } else {
            "\"rope_qkv_dispatches\":1,"
        };
        assert!(route.contains(want), "off {off}, order {order}: {route}");
        assert!(
            route.contains(if off {
                "\"post_qkv_dispatches\":6,"
            } else {
                "\"post_qkv_dispatches\":3,"
            }),
            "off {off}: {route}"
        );
        bits.push(kc.read()?.iter().map(|v| v.to_bits()).collect());
        bits.push(vc.read()?.iter().map(|v| v.to_bits()).collect());
        runs.push(bits);
    }
    tensil_metal_test_rope_qkv_off(false);
    let names = [
        "Q at 32",
        "K rows at 32",
        "Q at 512",
        "K rows at 512",
        "K cache",
        "V cache",
    ];
    for (i, name) in names.iter().enumerate() {
        for pair in runs.chunks(2) {
            let at = pair[0][i].iter().zip(&pair[1][i]).position(|(a, b)| a != b);
            assert_eq!(at, None, "{name} bits");
        }
    }
    Ok(())
}

// Graphs the RoPE GEMM must still take or decline, each against itself with the GEMM off, bit for bit:
// rotated Q requested before K and V's caches (taken); the same with raw pre-bias K requested after the
// other results (declined, since the GEMM never writes the projection); and Q and K rotated by V's
// appended rows (declined, since V's result is their rotation).
#[cfg(all(test, tensil_cubecl))]
#[test]
fn rope_qkv_guards_roots_and_side_inputs() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    const IN: usize = 1536;
    if std::env::var_os("TENSIL_FP32_GEMM").is_none()
        || std::env::var_os("TENSIL_POST_QKV").is_none()
    {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut random = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.
            })
            .collect()
    };
    let widths = [1536, 256, 256];
    let weights: Vec<_> = widths
        .iter()
        .map(|&w| {
            let bits = random(w * IN)
                .iter()
                .map(|v| ((v / 64.).to_bits() >> 16) as u16)
                .collect::<Vec<_>>();
            (bits, random(w))
        })
        .collect();
    let (xs, rots) = (random(512 * IN), random(512 * 256));
    let mut runs = Vec::new();
    for (case, off) in ["q first", "raw k", "v rotates"]
        .into_iter()
        .flat_map(|c| [(c, true), (c, false)])
    {
        tensil_metal_test_rope_qkv_off(off);
        // V's appended rows can rotate Q and K only when they are the chunk's own 512 rows.
        let (tokens, keys) = match case {
            "v rotates" => (Dim::from(512), Dim::from(512)),
            _ => (Dim::dynamic(1..=512)?, Dim::dynamic(1..=1024)?),
        };
        let slot = Input::new((tokens, IN))?;
        let rot_slot = Input::new((tokens, 1, 64, 2, 2))?;
        // Raw K reads an input x, whose slot no result can take, so only the root check declines it.
        let x = match case {
            "raw k" => Tensor::input(&slot),
            _ => (&Tensor::input(&slot) + &Tensor::input(&slot))?,
        };
        let project = |k: usize| -> Result<(Tensor<2>, Tensor<2>)> {
            let (bits, bias) = &weights[k];
            let p = x.project(&Linear::dense_bf16([widths[k], IN], bits.clone())?)?;
            let biased = (&p + &Tensor::constant_owned([widths[k]], bias.clone())?)?;
            Ok((p, biased))
        };
        let rope = |t: Tensor<2>, heads: usize, rot: &Tensor<5>| -> Result<Tensor<2>> {
            let pairs = t
                .reshape((tokens, heads, 2, 64, 1))?
                .permute([0, 1, 3, 2, 4])?;
            rot.matmul(&pairs)?
                .permute([0, 1, 3, 2, 4])?
                .reshape((tokens, heads * 128))
        };
        let mut outputs = Outputs::new();
        let mut results = Vec::new();
        let mut rot = Tensor::input(&rot_slot);
        if case == "v rotates" {
            let (rows, cache) = project(2)?.1.append_rows(keys, &mut outputs)?;
            results.push(cache);
            rot = rows.reshape((tokens, 1, 64, 2, 2))?;
        }
        let q = rope(project(0)?.1, 12, &rot)?;
        if case != "v rotates" {
            results.push(outputs.request(&q));
        }
        let (raw, biased) = project(1)?;
        let (k, key) = rope(biased, 2, &rot)?.append_rows(keys, &mut outputs)?;
        results.push(key);
        if case != "v rotates" {
            results.push(project(2)?.1.append_rows(keys, &mut outputs)?.1);
        }
        results.push(outputs.request(&(&k + &k)?));
        if case == "v rotates" {
            results.push(outputs.request(&(&q + &q)?));
        }
        if case == "raw k" {
            results.push(outputs.request(&raw));
        }
        let mut ws = device.workspace()?;
        let plan = outputs.prepare(&mut ws)?;
        let mut buffers = results
            .iter()
            .map(|r| r.reserve(device))
            .collect::<Result<Vec<_>>>()?;
        let (mut xb, mut rb) = (slot.reserve(device)?, rot_slot.reserve(device)?);
        xb.fill([512, IN], |i| xs[i])?;
        rb.fill([512, 1, 64, 2, 2], |i| rots[i])?;
        device.bf16_route(true);
        let binds: Vec<_> = results
            .iter()
            .zip(buffers.iter_mut())
            .map(|(r, b)| r.bind(b))
            .collect();
        let (x, r) = (slot.bind(&xb), rot_slot.bind(&rb));
        match (case, binds.len()) {
            ("v rotates", 4) => plan.run(&mut ws, [x], <[_; 4]>::try_from(binds).ok().unwrap())?,
            (_, 4) => plan.run(&mut ws, (x, r), <[_; 4]>::try_from(binds).ok().unwrap())?,
            _ => plan.run(&mut ws, (x, r), <[_; 5]>::try_from(binds).ok().unwrap())?,
        }
        let route = device.bf16_route(true).unwrap();
        let want = !off && case == "q first";
        let want = format!("\"rope_qkv_dispatches\":{},", usize::from(want));
        assert!(route.contains(&want), "{case}, off {off}: {route}");
        let bits = buffers
            .iter_mut()
            .map(|b| Ok(b.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>()))
            .collect::<Result<Vec<_>>>()?;
        runs.push((case, bits));
    }
    tensil_metal_test_rope_qkv_off(false);
    for pair in runs.chunks(2) {
        for (i, (a, b)) in pair[0].1.iter().zip(&pair[1].1).enumerate() {
            let at = a.iter().zip(b).position(|(a, b)| a != b);
            assert_eq!(at, None, "{}, result {i} bits", pair[0].0);
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl))]
thread_local!(pub(crate) static STOCK_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

#[cfg(test)]
thread_local!(static GEMV_MISS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

// Concat of 4-, 2- and 1-byte parts of uneven widths, two and three parts at once, and F32 appends past
// rows already held, against the stock kernels.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_copies_match_the_stock_kernels() -> Result<()> {
    fn run<T: crate::Element + Copy>(
        value: impl Fn(u32) -> T,
        key: impl Fn(&T) -> u32,
    ) -> Result<()> {
        use crate::{Device, Dim, Input, Outputs, Tensor};
        let device = Device::Metal;
        let tokens = Dim::dynamic(1..=40)?;
        let (a, b, c) = (
            Input::<2, T>::new((tokens, 3))?,
            Input::<2, T>::new((tokens, 17))?,
            Input::<2, T>::new((tokens, 6))?,
        );
        let f = Input::new((tokens, 5))?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let (x, y, z) = (Tensor::input(&a), Tensor::input(&b), Tensor::input(&c));
            let y2 = outputs.request(&Tensor::concat(&[&x, &y], 1)?);
            let y3 = outputs.request(&Tensor::concat(&[&y, &z, &x], 1)?);
            let batch = outputs.request(&Tensor::concat(
                &[&z.swap_axes(0, 1)?, &x.swap_axes(0, 1)?],
                0,
            )?);
            let (_, history) =
                Tensor::input(&f).append_rows(Dim::dynamic(1..=80)?, &mut outputs)?;
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut ab, mut bb, mut cb) =
                (a.reserve(device)?, b.reserve(device)?, c.reserve(device)?);
            let mut fb = f.reserve(device)?;
            let (mut o2, mut o3) = (y2.reserve(device)?, y3.reserve(device)?);
            let mut joined = batch.reserve(device)?;
            let mut h = history.reserve(device)?;
            let mut got = Vec::new();
            for (n, salt) in [(40, 1u32), (1, 7), (39, 3)] {
                let bits = |i: usize, k: u32| (i as u32 ^ salt).wrapping_mul(2654435761 ^ (k << 1));
                ab.fill([n, 3], |i| value(bits(i, 1)))?;
                bb.fill([n, 17], |i| value(bits(i, 2)))?;
                cb.fill([n, 6], |i| value(bits(i, 3)))?;
                fb.fill([n, 5], |i| f32::from_bits(bits(i, 4)))?;
                plan.run(
                    &mut ws,
                    (a.bind(&ab), b.bind(&bb), c.bind(&cb), f.bind(&fb)),
                    [
                        y2.bind(&mut o2),
                        y3.bind(&mut o3),
                        batch.bind(&mut joined),
                        history.bind(&mut h),
                    ],
                )?;
                let keys = |v: &[T]| v.iter().map(&key).collect::<Vec<_>>();
                assert_eq!(joined.shape(), Some([9, n]));
                for (j, row) in joined.read()?.chunks_exact(n).enumerate() {
                    for (i, v) in row.iter().enumerate() {
                        let expected = if j < 6 {
                            bits(i * 6 + j, 3)
                        } else {
                            bits(i * 3 + j - 6, 1)
                        };
                        assert_eq!(key(v), key(&value(expected)));
                    }
                }
                got.push((keys(o2.read()?), keys(o3.read()?)));
            }
            let h: Vec<u32> = h.read()?.iter().map(|v| v.to_bits()).collect();
            runs.push((got, h));
        }
        assert_eq!(runs[0], runs[1], "{}", std::any::type_name::<T>());
        Ok(())
    }
    run(f32::from_bits, |v| v.to_bits())?;
    run(|b| b as u16, |&v| v.into())?;
    run(|b| b as u8, |&v| v.into())
}

#[cfg(all(test, tensil_cubecl))]
thread_local!(static CONV_PIPELINE: std::cell::Cell<Option<NonNull<c_void>>> = const { std::cell::Cell::new(None) });

#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_conv2d_matches_the_stock_kernel() -> Result<()> {
    use crate::{Conv2d, Device, Input, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let x = Input::new([2, 6, 7, 9])?;
    let mut xb = x.reserve(device)?;
    xb.fill([2, 6, 7, 9], |i| {
        match (i / (6 * 7 * 9), i / 9 % 7, i % 9) {
            (1, 0 | 6, 0 | 8) => f32::NAN,
            (1, 0 | 6, 4) | (1, 3, 0 | 8) => f32::INFINITY,
            _ => (i % 37) as f32 / 7. - 2.,
        }
    })?;
    let mut ws = device.workspace()?;
    let wide = 1usize << 32;
    let base = Conv2d {
        stride: [1, 2],
        padding: [[2, 2], [1, 0]],
        dilation: [2, 1],
        groups: 2,
    };
    let border = Conv2d {
        padding: [[3; 2]; 2],
        groups: 2,
        ..Conv2d::default()
    };
    for (params, kh, kw) in [
        base,
        Conv2d {
            padding: [[wide + 2; 2], [1, 0]],
            dilation: [wide + 2, 1],
            ..base
        },
        // Output column 2 reaches input column 0 only if the high padding word has the right weight.
        Conv2d {
            stride: [wide + 1, wide / 2],
            padding: [[wide + 1; 2], [wide; 2]],
            ..base
        },
    ]
    .into_iter()
    .flat_map(|params| [(params, 3, 2), (params, 3, 3)])
    .chain([(border, 2, 3), (border, 3, 3)])
    // 25 taps take the unrolled arm and 26 the loop.
    .chain([(5, 5), (2, 13)].map(|(kh, kw)| {
        let taps = Conv2d {
            padding: [[2; 2], [3; 2]],
            ..border
        };
        (taps, kh, kw)
    })) {
        let filter = [4, 3, kh, kw];
        let w = Input::new(filter)?;
        let mut wb = w.reserve(device)?;
        let is_border = params.padding == border.padding;
        wb.fill(filter, |i| match (is_border, i) {
            (true, 0) => f32::NAN,
            (true, 1) => f32::INFINITY,
            _ => (i % 17) as f32 / 3. - 3.,
        })?;
        let y = Tensor::input(&x).conv2d(&Tensor::input(&w), params)?;
        let mut run = |stock| -> Result<Vec<u32>> {
            let mut outputs = Outputs::new();
            let out = outputs.request(&y);
            STOCK_COPY.set(stock);
            CONV_PIPELINE.set(None);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let selected = CONV_PIPELINE.get().unwrap();
            assert_eq!(
                selected.as_ptr() == unsafe { tensil_metal_conv2d_pipeline() },
                stock
            );
            let mut dst = out.reserve(device)?;
            plan.run(&mut ws, [x.bind(&xb), w.bind(&wb)], [out.bind(&mut dst)])?;
            Ok(dst.read()?.iter().map(|v| v.to_bits()).collect())
        };
        let generated = run(false)?;
        assert_eq!(generated, run(true)?);
        if is_border {
            assert_eq!(generated[generated.len() / 2], 0.0f32.to_bits());
        }
    }
    Ok(())
}

// Strided views (permutes) of 4-, 2- and 1-byte elements and dense matmuls of odd and even widths against
// the stock kernels. Random bits make NaN payloads, and -0 weights make -0 products.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_views_match_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    fn views<T: crate::Element + Copy>(
        value: impl Fn(u32) -> T,
        key: impl Fn(&T) -> u32,
    ) -> Result<()> {
        let device = Device::Metal;
        let x = Input::<3, T>::new((Dim::dynamic(1..=9)?, 5, 7))?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let t = Tensor::input(&x);
            let a = outputs.request(&t.permute([2, 0, 1])?);
            let b = outputs.request(&t.permute([1, 2, 0])?);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut xb, mut ab, mut bb) =
                (x.reserve(device)?, a.reserve(device)?, b.reserve(device)?);
            let mut got = Vec::new();
            for n in [9u32, 1, 4] {
                xb.fill([n as usize, 5, 7], |i| {
                    value((i as u32 + 3 * n).wrapping_mul(2654435761))
                })?;
                plan.run(&mut ws, [x.bind(&xb)], [a.bind(&mut ab), b.bind(&mut bb)])?;
                for v in [ab.read()?, bb.read()?] {
                    got.push(v.iter().map(&key).collect::<Vec<_>>());
                }
            }
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1], "{}", std::any::type_name::<T>());
        Ok(())
    }
    views(f32::from_bits, |v| v.to_bits())?;
    views(|b| b as u16, |&v| v.into())?;
    views(|b| b as u8, |&v| v.into())?;

    let device = Device::Metal;
    for width in [1usize, 2, 7, 128] {
        let (lhs, rhs) = (
            Input::new((3, Dim::dynamic(1..=6)?, width))?,
            Input::new((3, width, 5))?,
        );
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&lhs).matmul(&Tensor::input(&rhs))?);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut lb, mut rb, mut yb) = (
                lhs.reserve(device)?,
                rhs.reserve(device)?,
                y.reserve(device)?,
            );
            let mut got = Vec::new();
            for n in [6, 1] {
                let v = |i: usize, k: usize| ((i * 2654435761 + k) % 4093) as f32 / 512. - 4.;
                lb.fill([3, n, width], |i| v(i, n))?;
                rb.fill([3, width, 5], |i| {
                    if i % 11 == 0 {
                        -0.
                    } else {
                        v(i, 7) * 1e-3
                    }
                })?;
                plan.run(&mut ws, (lhs.bind(&lb), rhs.bind(&rb)), [y.bind(&mut yb)])?;
                got.push(yb.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1], "matmul width {width}");
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
unsafe extern "C" {
    fn tensil_metal_test_matmuls(pipeline: *mut c_void, count: u32, views: u32) -> bool;
    fn tensil_metal_test_softmax(stock: bool, points: u32) -> bool;
    fn tensil_metal_test_group_norm(stock: bool) -> bool;
    fn tensil_metal_test_layer_norm(stock: bool) -> bool;
    fn tensil_metal_test_clip_embedding(stock: bool, views: u32) -> bool;
    fn tensil_metal_test_quick_gelu(stock: bool) -> bool;
    fn tensil_metal_test_views_points(
        stock: bool,
        view: *mut c_void,
        views: u32,
        points: u32,
    ) -> bool;
    fn tensil_metal_test_timestep(stock: bool) -> bool;
    fn tensil_metal_test_conv(stock: bool, views: u32, points: u32, join: bool) -> bool;
}

// Both kernels get the same folded strides. shaped_cross_attention checks the fold against FP64;
// compare the two dots separately here so softmax cannot hide a difference in the scores.
#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_matmuls_match_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    fn sample(batch: usize, input: u32, i: usize) -> f32 {
        let h = (i as u32 ^ (input * 1013 + batch as u32)).wrapping_mul(0x9e3779b1);
        if h.is_multiple_of(11) {
            return -0.;
        }
        (h >> 8) as f32 / 8388608. - 1.
    }
    fn check<const N: usize, const D: usize, const R: usize>(
        inputs: [&Input<D>; N],
        y: Tensor<R>,
        dots: u32,
        views: u32,
        points: u32,
    ) -> Result<Vec<(usize, Vec<u32>)>> {
        let device = Device::Metal;
        let mut buffers = inputs
            .iter()
            .map(|x| x.reserve(device))
            .collect::<Result<Vec<_>>>()?;
        let hand = unsafe { tensil_metal_matmul_pipeline() };
        let generated = MatmulPlan::new(None)?.0.as_ptr();
        assert_ne!(hand, generated);
        let mut runs = Vec::new();
        for pipeline in [hand, generated] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let out = outputs.request(&y);
            STOCK_COPY.set(pipeline == hand);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut dst = out.reserve(device)?;
            let mut got = Vec::new();
            for batch in [2, 1] {
                for (j, buf) in buffers.iter_mut().enumerate() {
                    let mut shape = inputs[j].dims().map(Dim::max);
                    shape[0] = batch;
                    buf.fill(shape, |i| sample(batch, j as u32, i))?;
                }
                let args: [_; N] = std::array::from_fn(|i| inputs[i].bind(&buffers[i]));
                plan.run(&mut ws, args, [out.bind(&mut dst)])?;
                assert!(unsafe { tensil_metal_test_matmuls(pipeline, dots, views) });
                if dots == 2 {
                    assert!(unsafe { tensil_metal_test_softmax(pipeline == hand, points) });
                }
                let mut shape = y.dims().map(Dim::max);
                shape[0] = batch;
                assert_eq!(dst.shape(), Some(shape));
                let bits = dst.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                if batch == 2 {
                    assert_ne!(bits[..bits.len() / 2], bits[bits.len() / 2..]);
                }
                got.push((batch, bits));
            }
            runs.push(got);
        }
        assert!(runs[0] == runs[1], "matmul bits differ for {:?}", y.dims());
        Ok(runs.pop().unwrap())
    }
    let batch = Dim::dynamic(1..=2)?;
    let tokens = 6 * 10;
    let q = Input::new((batch, tokens, 64))?;
    let k = Input::new((batch, tokens, 64))?;
    let v = Input::new((batch, tokens, 64))?;
    let p = Input::new((batch, tokens, tokens))?;
    let scores = Tensor::input(&q).matmul(&Tensor::input(&k).swap_axes(1, 2)?)?;
    let values = Tensor::input(&v);
    check([&q, &k], scores.clone(), 1, 0, 0)?;
    check([&p, &v], Tensor::input(&p).matmul(&values)?, 1, 0, 0)?;
    let context = (&scores * 0.125).softmax(2)?.matmul(&values)?;
    check([&q, &k, &v], context, 2, 0, 4)?;

    for (heads, queries, keys, dim, causal) in [
        (8, 15, 77, 40, false),
        (8, 13, 77, 80, false),
        (8, 14, 14, 160, false),
        (8, 13, 77, 128, false),
        (8, 13, 1, 128, false),
        (3, 5, 7, 11, false),
        (12, 77, 77, 64, true),
    ] {
        let q = Input::new((batch, queries, heads, dim))?;
        let k = Input::new((batch, keys, heads, dim))?;
        let v = Input::new((batch, keys, heads, dim))?;
        let p = Input::new((batch, heads, queries, keys))?;
        let query = Tensor::input(&q).swap_axes(1, 2)?;
        let key = Tensor::input(&k).move_axis(1, 3)?;
        let scores = query.matmul(&key)?;
        let values = Tensor::input(&v).swap_axes(1, 2)?;
        check([&q, &k], scores.clone(), 1, 0, 0)?;
        check([&p, &v], Tensor::input(&p).matmul(&values)?, 1, 0, 0)?;
        let scale = (dim as f32).sqrt().recip();
        let logits = if causal {
            (&query * scale).matmul(&key)?.mask_causal()?
        } else {
            &scores * scale
        };
        let probs = logits.softmax(3)?;
        let context =
            probs
                .matmul(&values)?
                .swap_axes(1, 2)?
                .reshape((batch, queries, heads * dim))?;
        let (views, points) = if causal { (2, 5) } else { (1, 4) };
        for (n, bits) in check([&q, &k, &v], context, 2, views, points)? {
            assert_eq!(bits.len(), n * queries * heads * dim);
            let at = |input, i| f64::from(sample(n, input, i));
            let mut weights = vec![0.; keys];
            for (row, output) in bits.chunks_exact(dim).enumerate() {
                let first = row / (heads * queries) * keys * heads + row % heads;
                let visible = if causal {
                    row / heads % queries + 1
                } else {
                    keys
                };
                let weights = &mut weights[..visible];
                for (j, weight) in weights.iter_mut().enumerate() {
                    let dot: f64 = (0..dim)
                        .map(|d| at(0, row * dim + d) * at(1, (first + j * heads) * dim + d))
                        .sum();
                    *weight = (dot / (dim as f64).sqrt()).exp();
                }
                let sum = weights.iter().sum::<f64>();
                for (d, &v) in output.iter().enumerate() {
                    let weighted: f64 = weights
                        .iter()
                        .enumerate()
                        .map(|(j, w)| w * at(2, (first + j * heads) * dim + d))
                        .sum();
                    assert!(
                        (f64::from(f32::from_bits(v)) - weighted / sum).abs() < 2e-6,
                        "width {dim}, batch {n}, row {row}, channel {d}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_softmax_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};

    fn check<const R: usize>(shape: [usize; R]) -> Result<()> {
        let device = Device::Metal;
        let keys = shape[R - 1];
        let x = Input::new(shape)?;
        let mut logits = x.reserve(device)?;
        // Each tail term is below half an ulp at one. Reverse the row to sum the tails first.
        logits.fill(shape, |i| {
            let k = i % keys;
            match i / keys % 3 {
                0 if k == 0 => 0.,
                1 if k == keys - 1 => 0.,
                2 => (k * 17 % 31) as f32 * 0.125,
                _ => -16.7,
            }
        })?;
        let p = Tensor::input(&x).softmax(R - 1)?;
        let dim = if R == 3 { 64 } else { 40 };
        let values = (0..keys * dim)
            .map(|i| (i * 13 % 251) as f32 / 64. - 2.)
            .collect();
        let y = p.matmul(&Tensor::constant_owned([keys, dim], values)?)?;
        let hand = unsafe { tensil_metal_matmul_pipeline() };
        let generated = MatmulPlan::new(None)?.0.as_ptr();
        assert_ne!(hand, generated);
        let mut runs = Vec::new();
        for pipeline in [hand, generated] {
            let stock = pipeline == hand;
            let mut outputs = Outputs::new();
            let prob = outputs.request(&p);
            let dot = outputs.request(&y);
            let mut ws = device.workspace()?;
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let mut a = prob.reserve(device)?;
            let mut b = dot.reserve(device)?;
            plan?.run(
                &mut ws,
                [x.bind(&logits)],
                [prob.bind(&mut a), dot.bind(&mut b)],
            )?;
            assert!(unsafe { tensil_metal_test_softmax(stock, 3) });
            assert!(unsafe { tensil_metal_test_matmuls(pipeline, 1, 0) });
            let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let probabilities = a.read()?;
            assert!(probabilities[0] > probabilities[keys - 1]);
            assert!(probabilities[keys] < probabilities[2 * keys - 1]);
            runs.push((bits(probabilities), bits(b.read()?)));
        }
        assert!(runs[0].0 == runs[1].0, "probabilities differ for {shape:?}");
        assert!(runs[0].1 == runs[1].1, "dots differ for {shape:?}");
        Ok(())
    }
    for keys in [77, 2049, 4096, 16384] {
        check([1, 3, keys])?;
        check([1, 8, 3, keys])?;
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_causal_softmax_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let tokens = 77;
    let shape = [2, 12, tokens, tokens];
    let slot = Input::new(shape)?;
    let mut logits = slot.reserve(device)?;
    let score = |i: usize| ((i * 17 % 97) as f32 - 48.) / 16.;
    logits.fill(shape, score)?;
    let masked = Tensor::input(&slot).mask_causal()?;
    let probs = masked.softmax(3)?;
    let mut runs = Vec::new();
    for stock in [true, false] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let raw = outputs.request(&masked);
        let prob = outputs.request(&probs);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let mut a = raw.reserve(device)?;
        let mut b = prob.reserve(device)?;
        plan?.run(
            &mut ws,
            [slot.bind(&logits)],
            [raw.bind(&mut a), prob.bind(&mut b)],
        )?;
        assert!(unsafe { tensil_metal_test_softmax(stock, 4) });
        let probabilities = b.read()?;
        for (i, &value) in a.read()?.iter().enumerate() {
            let visible = i % tokens <= i / tokens % tokens;
            let expected = if visible { score(i) } else { f32::NEG_INFINITY };
            assert_eq!(value.to_bits(), expected.to_bits(), "score {i}");
            if visible {
                assert!(probabilities[i] > 0. && probabilities[i] <= 1.);
            } else {
                assert_eq!(probabilities[i].to_bits(), 0, "masked probability {i}");
            }
        }
        runs.push(
            probabilities
                .iter()
                .map(|p| p.to_bits())
                .collect::<Vec<_>>(),
        );
    }
    assert!(runs[0] == runs[1], "causal probabilities differ");
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_group_norm_matches_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let batch = Dim::dynamic(1..=2)?;
    for (c, h, w, eps) in [(32, 7, 9, 1e-6), (64, 64, 64, 1e-6), (320, 64, 64, 1e-5)] {
        let shape = (batch, c, h, w);
        let width = c * h * w / 32;
        let slot = Input::new(shape)?;
        let mut x = slot.reserve(device)?;
        let norm = Tensor::input(&slot)
            .reshape((batch, 32, width))?
            .layer_norm(2, eps)?
            .reshape(shape)?;
        let gain =
            Tensor::constant_owned([c, 1, 1], (0..c).map(|i| i as f32 / c as f32).collect())?;
        let bias =
            Tensor::constant_owned([c, 1, 1], (0..c).map(|i| (i % 7) as f32 - 3.).collect())?;
        let affine = norm.mul(&gain)?.add(&bias)?;
        let mut reference = std::collections::VecDeque::new();
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let raw = outputs.request(&norm);
            let scaled = outputs.request(&affine);
            let activated = outputs.request(&affine.silu());
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut a = raw.reserve(device)?;
            let mut b = scaled.reserve(device)?;
            let mut y = activated.reserve(device)?;
            for n in [2, 1] {
                let dims = [n, c, h, w];
                x.fill(dims, |i| {
                    let v = ((i * 17 + n) % 79) as f32 - 39.;
                    match i / width {
                        0 => -0.,
                        1 => 1024. + v / 8192.,
                        2 => v * 0.1,
                        _ => v / 16.,
                    }
                })?;
                plan.run(
                    &mut ws,
                    &x,
                    [
                        raw.bind(&mut a),
                        scaled.bind(&mut b),
                        activated.bind(&mut y),
                    ],
                )?;
                assert!(unsafe { tensil_metal_test_group_norm(stock) });
                for (stage, dst) in [("norm", &mut a), ("affine", &mut b), ("silu", &mut y)] {
                    assert_eq!(dst.shape(), Some(dims));
                    let bits = dst.read()?.iter().map(|v| v.to_bits());
                    if stock {
                        reference.push_back(bits.collect::<Vec<_>>());
                    } else {
                        assert!(
                            bits.eq(reference.pop_front().unwrap()),
                            "{stage} bits differ for {dims:?}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_layer_norm_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    for (tokens, width) in [(7, 32), (77, 768)] {
        let shape = [2, tokens, width];
        let slot = Input::new(shape)?;
        let mut x = slot.reserve(device)?;
        x.fill(shape, |i| {
            let v = ((i * 17 % 97) as f32 - 48.) / 13.;
            match i / width {
                0 => 1024.,
                1 => 1024. + v / 1024.,
                _ => v,
            }
        })?;
        let gain: Vec<_> = (0..width).map(|i| (i % 23) as f32 / 7. - 1.).collect();
        let bias: Vec<_> = (0..width).map(|i| (i % 19) as f32 / 11. - 0.5).collect();
        let norm = Tensor::input(&slot).layer_norm(2, 1e-5)?;
        let affine = norm
            .mul(&Tensor::constant([width], &gain)?)?
            .add(&Tensor::constant([width], &bias)?)?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let raw = outputs.request(&norm);
            let out = outputs.request(&affine);
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let mut a = raw.reserve(device)?;
            let mut b = out.reserve(device)?;
            plan?.run(&mut ws, &x, [raw.bind(&mut a), out.bind(&mut b)])?;
            assert!(unsafe { tensil_metal_test_layer_norm(stock) });
            let (a, b) = (a.read()?, b.read()?);
            assert_eq!(&b[..width], &bias);
            for i in 0..2 * tokens * width {
                let col = i % width;
                let expected = a[i] * gain[col] + bias[col];
                assert_eq!(b[i].to_bits(), expected.to_bits(), "affine element {i}");
            }
            runs.push(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert!(runs[0] == runs[1], "layer norm bits differ for {shape:?}");
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_clip_embedding_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let weight = |i: usize| (i as f32 - 16000.) / 113.;
    let table = Linear::dense([1000, 32], (0..1000 * 32).map(weight).collect())?;
    let position = |i: usize| (i as f32 - 1232.) / 71.;
    let positions = Tensor::constant_owned([77, 32], (0..77 * 32).map(position).collect())?;
    for n in [7, 77] {
        let slot = Input::<2, u32>::new([2, n])?;
        let mut ids = slot.reserve(device)?;
        let token = |i: usize| match i % n {
            0 => 999,
            1 => 0,
            _ => (i * 37 % 1000) as u32,
        };
        ids.fill([2, n], token)?;
        let words = Tensor::input(&slot).embedding(&table)?;
        let sum = if n == 77 {
            words.add(&positions)?
        } else {
            words.add(&positions.narrow(0, 0, n)?)?
        };
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let raw = outputs.request(&words);
            let out = outputs.request(&sum);
            STOCK_EMBEDDING.set(stock);
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            STOCK_EMBEDDING.set(false);
            let mut a = raw.reserve(device)?;
            let mut b = out.reserve(device)?;
            plan?.run(&mut ws, &ids, [raw.bind(&mut a), out.bind(&mut b)])?;
            assert!(
                unsafe { tensil_metal_test_clip_embedding(stock, u32::from(n < 77)) },
                "{n} tokens, stock={stock}"
            );
            let (a, b) = (a.read()?, b.read()?);
            for i in 0..2 * n * 32 {
                let word = weight(token(i / 32) as usize * 32 + i % 32);
                let expected = word + position(i % (n * 32));
                assert_eq!(a[i].to_bits(), word.to_bits(), "token element {i}");
                assert_eq!(b[i].to_bits(), expected.to_bits(), "sum element {i}");
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_quick_gelu_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let shape = [2, 77, 3072];
    let slot = Input::new(shape)?;
    let mut x = slot.reserve(device)?;
    // Straddle the sigmoid tail at -80 after scaling, including subnormal gates.
    let sample = |i: usize| match i % 521 {
        0 => -0.,
        1 => -47.,
        2 => -47.01,
        3 => -55.,
        4 => -62.,
        _ => ((i * 37 % 523) as f32 - 261.) / 19.,
    };
    x.fill(shape, sample)?;
    let input = Tensor::input(&slot);
    let scaled = &input * 1.702;
    let gate = scaled.sigmoid();
    let product = input.mul(&gate)?;
    let mut runs = Vec::new();
    for stock in [true, false] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let t = outputs.request(&scaled);
        let g = outputs.request(&gate);
        let y = outputs.request(&product);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let mut a = t.reserve(device)?;
        let mut b = g.reserve(device)?;
        let mut c = y.reserve(device)?;
        plan?.run(
            &mut ws,
            &x,
            [t.bind(&mut a), g.bind(&mut b), y.bind(&mut c)],
        )?;
        assert!(unsafe { tensil_metal_test_quick_gelu(stock) });
        let (a, b, c) = (a.read()?, b.read()?, c.read()?);
        assert!(b[3].is_subnormal());
        assert_eq!(b[4].to_bits(), 0);
        for i in 0..shape.iter().product() {
            assert_eq!(a[i].to_bits(), (sample(i) * 1.702).to_bits(), "scale {i}");
            assert_eq!(c[i].to_bits(), (sample(i) * b[i]).to_bits(), "product {i}");
        }
        runs.push(b.iter().map(|g| g.to_bits()).collect::<Vec<_>>());
    }
    assert!(runs[0] == runs[1], "QuickGELU sigmoid bits differ");
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_geglu_matches_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let batch = Dim::dynamic(1..=2)?;
    let hand = unsafe { tensil_metal_view_pipeline() };
    let generated = ViewPlan::new(4)?.pipeline.as_ptr();
    assert_ne!(hand, generated);
    for width in [33, 1280, 2560, 5120] {
        let slot = Input::new((batch, 15, 2 * width))?;
        let mut x = slot.reserve(device)?;
        let bias: Vec<_> = (0..2 * width)
            .map(|i| (i % 23) as f32 / 32. - 0.5)
            .collect();
        let projected = Tensor::input(&slot).add(&Tensor::constant([2 * width], &bias)?)?;
        let [value, gate] = projected.split_axis(2)?;
        let active = gate.gelu();
        let product = value.mul(&active)?;
        let mut runs = Vec::new();
        for view in [hand, generated] {
            let stock = view == hand;
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let halves = [outputs.request(&value), outputs.request(&gate)];
            let gelu = outputs.request(&active);
            let out = outputs.request(&product);
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut a = halves[0].reserve(device)?;
            let mut b = halves[1].reserve(device)?;
            let mut g = gelu.reserve(device)?;
            let mut y = out.reserve(device)?;
            let mut bits = Vec::new();
            for n in [2, 1] {
                let sample = |i: usize| ((i * 37 + n) % 521) as f32 / 32. - 8.;
                x.fill([n, 15, 2 * width], sample)?;
                plan.run(
                    &mut ws,
                    &x,
                    [
                        halves[0].bind(&mut a),
                        halves[1].bind(&mut b),
                        gelu.bind(&mut g),
                        out.bind(&mut y),
                    ],
                )?;
                assert!(unsafe { tensil_metal_test_views_points(stock, view, 2, 3) });
                for dst in [&a, &b, &g, &y] {
                    assert_eq!(dst.shape(), Some([n, 15, width]));
                }
                let (a, b, g, y) = (a.read()?, b.read()?, g.read()?, y.read()?);
                for i in 0..n * 15 * width {
                    let col = i % width;
                    let j = i / width * 2 * width + col;
                    assert_eq!(a[i].to_bits(), (sample(j) + bias[col]).to_bits());
                    assert_eq!(
                        b[i].to_bits(),
                        (sample(j + width) + bias[col + width]).to_bits()
                    );
                    assert_eq!(y[i].to_bits(), (a[i] * g[i]).to_bits());
                    bits.push(g[i].to_bits());
                }
            }
            runs.push(bits);
        }
        assert!(runs[0] == runs[1], "GEGLU bits differ at width {width}");
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_guidance_matches_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let slot = Input::new((2, 4, Dim::dynamic(1..=64)?, Dim::dynamic(1..=64)?))?;
    let mut x = slot.reserve(device)?;
    let [u, c] = Tensor::input(&slot).split_axis(0)?;
    let guided = u.add(&(&c.sub(&u)? * 3.5))?;
    let hand = unsafe { tensil_metal_view_pipeline() };
    let generated = ViewPlan::new(4)?.pipeline.as_ptr();
    assert_ne!(hand, generated);
    for view in [hand, generated] {
        let stock = view == hand;
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let halves = [outputs.request(&u), outputs.request(&c)];
        let out = outputs.request(&guided);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let mut a = halves[0].reserve(device)?;
        let mut b = halves[1].reserve(device)?;
        let mut y = out.reserve(device)?;
        for [h, w] in [[64, 64], [5, 9]] {
            let sample = |i: usize| ((i * 37 + w) % 521) as f32 / 31. - 8.;
            x.fill([2, 4, h, w], sample)?;
            plan.run(
                &mut ws,
                &x,
                [
                    halves[0].bind(&mut a),
                    halves[1].bind(&mut b),
                    out.bind(&mut y),
                ],
            )?;
            assert!(unsafe { tensil_metal_test_views_points(stock, view, 2, 3) });
            for dst in [&a, &b, &y] {
                assert_eq!(dst.shape(), Some([1, 4, h, w]));
            }
            let (a, b, y) = (a.read()?, b.read()?, y.read()?);
            let len = 4 * h * w;
            for i in 0..len {
                let (u, c) = (sample(i), sample(i + len));
                assert_eq!(a[i].to_bits(), u.to_bits());
                assert_eq!(b[i].to_bits(), c.to_bits());
                assert_eq!(y[i].to_bits(), (u + (c - u) * 3.5).to_bits());
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_layout_matches_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let batch = Dim::dynamic(1..=2)?;
    let hand = unsafe { tensil_metal_view_pipeline() };
    let generated = ViewPlan::new(4)?.pipeline.as_ptr();
    assert_ne!(hand, generated);
    for (c, h, w) in [(32, 6, 10), (320, 64, 64)] {
        let plane = h * w;
        let spatial = Input::new((batch, c, h, w))?;
        let residual = Input::new((batch, plane, c))?;
        let mut x = spatial.reserve(device)?;
        let mut r = residual.reserve(device)?;
        let tokens = Tensor::input(&spatial).move_axis(1, 3)?.flatten(1..=2)?;
        let image = tokens
            .add(&Tensor::input(&residual))?
            .unflatten(1, [h, w])?
            .move_axis(3, 1)?;
        for view in [hand, generated] {
            let stock = view == hand;
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let raw = outputs.request(&tokens);
            let out = outputs.request(&image);
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut t = raw.reserve(device)?;
            let mut y = out.reserve(device)?;
            for n in [2, 1] {
                let sample = |i: usize| (i * 2 + n) as f32;
                let delta = |i: usize| -((i + 3 * n) as f32);
                x.fill([n, c, h, w], sample)?;
                r.fill([n, plane, c], delta)?;
                plan.run(&mut ws, (&x, &r), [raw.bind(&mut t), out.bind(&mut y)])?;
                assert!(unsafe { tensil_metal_test_views_points(stock, view, 2, 1) });
                assert_eq!(t.shape(), Some([n, plane, c]));
                assert_eq!(y.shape(), Some([n, c, h, w]));
                let (t, y) = (t.read()?, y.read()?);
                for b in 0..n {
                    for channel in 0..c {
                        for pixel in 0..plane {
                            let i = (b * c + channel) * plane + pixel;
                            let j = (b * plane + pixel) * c + channel;
                            assert_eq!(t[j].to_bits(), sample(i).to_bits());
                            assert_eq!(y[i].to_bits(), (sample(i) + delta(j)).to_bits());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_scheduler_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let shape = [1, 4, 6, 10];
    let sample = Input::new(shape)?;
    let predictions = (0..4)
        .map(|_| Input::new(shape))
        .collect::<Result<Vec<_>>>()?;
    let mix = Input::new([4])?;
    let scale = Input::new([2])?;
    let term = |i: usize| Tensor::input(&predictions[i]).mul(&Tensor::input(&mix).narrow(0, i, 1)?);
    let mut noise = term(0)?;
    for i in 1..4 {
        noise = noise.add(&term(i)?)?;
    }
    let next = Tensor::input(&sample)
        .mul(&Tensor::input(&scale).narrow(0, 0, 1)?)?
        .sub(&noise.mul(&Tensor::input(&scale).narrow(0, 1, 1)?)?)?;
    let value = |j: usize, i: usize| ((i * 37 + j * 101) % 521) as f32 / 31. - 8.;
    let mut x = sample.reserve(device)?;
    x.fill(shape, |i| value(4, i))?;
    let mut buffers = Vec::new();
    for (j, slot) in predictions.iter().enumerate() {
        let mut buf = slot.reserve(device)?;
        buf.fill(shape, |i| value(j, i))?;
        buffers.push(buf);
    }
    let mut m = mix.reserve(device)?;
    let mut s = scale.reserve(device)?;
    let hand = unsafe { tensil_metal_view_pipeline() };
    let generated = ViewPlan::new(4)?.pipeline.as_ptr();
    assert_ne!(hand, generated);
    for view in [hand, generated] {
        let stock = view == hand;
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let raw = outputs.request(&noise);
        let out = outputs.request(&next);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let mut n = raw.reserve(device)?;
        let mut y = out.reserve(device)?;
        for (weights, scales) in [
            ([1., 0., 0., 0.], [2.09, 1.17]),
            ([55. / 24., -59. / 24., 37. / 24., -9. / 24.], [1.15, 0.53]),
        ] {
            m.fill([4], |i| weights[i])?;
            s.fill([2], |i| scales[i])?;
            let bind = |i: usize| predictions[i].bind(&buffers[i]);
            plan.run(
                &mut ws,
                (&x, bind(0), bind(1), bind(2), bind(3), &m, &s),
                [raw.bind(&mut n), out.bind(&mut y)],
            )?;
            assert!(unsafe { tensil_metal_test_views_points(stock, view, 6, 10) });
            assert_eq!(n.shape(), Some(shape));
            assert_eq!(y.shape(), Some(shape));
            let (n, y) = (n.read()?, y.read()?);
            for i in 0..shape.iter().product() {
                let expected = value(0, i) * weights[0]
                    + value(1, i) * weights[1]
                    + value(2, i) * weights[2]
                    + value(3, i) * weights[3];
                assert_eq!(n[i].to_bits(), expected.to_bits());
                assert_eq!(
                    y[i].to_bits(),
                    (value(4, i) * scales[0] - expected * scales[1]).to_bits()
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_timestep_matches_stock() -> Result<()> {
    use crate::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let slot = Input::new([1])?;
    let mut x = slot.reserve(device)?;
    let half = 160;
    let indices = Tensor::constant_owned([1, 1, half], (0..half).map(|i| i as f32).collect())?;
    let angles = (&indices * (-10000_f32.ln() / half as f32))
        .exp()
        .mul(&Tensor::input(&slot))?;
    let time = Tensor::concat(&[&angles.cos(), &angles.sin()], 2)?;
    let mut runs = Vec::new();
    for stock in [true, false] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let raw = outputs.request(&angles);
        let out = outputs.request(&time);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let mut a = raw.reserve(device)?;
        let mut y = out.reserve(device)?;
        let mut bits = Vec::new();
        for step in [999., 0., 37.] {
            x.fill([1], |_| step)?;
            plan.run(&mut ws, &x, [raw.bind(&mut a), out.bind(&mut y)])?;
            assert!(unsafe { tensil_metal_test_timestep(stock) });
            assert_eq!(a.shape(), Some([1, 1, half]));
            assert_eq!(y.shape(), Some([1, 1, 2 * half]));
            let (a, y) = (a.read()?, y.read()?);
            for (i, &angle) in a.iter().enumerate() {
                let expected = step / 10000_f32.powf(i as f32 / half as f32);
                assert!((angle - expected).abs() <= 2e-6 * expected);
                assert!((y[i] - angle.cos()).abs() < 2e-6);
                assert!((y[half + i] - angle.sin()).abs() < 2e-6);
            }
            bits.extend(a.iter().chain(y.iter()).map(|v| v.to_bits()));
        }
        runs.push(bits);
    }
    assert!(runs[0] == runs[1], "timestep embedding bits differ");
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_time_bias_matches_stock() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let c = 320;
    let image = Input::new((2, c, Dim::dynamic(1..=64)?, Dim::dynamic(1..=64)?))?;
    let time = Input::new([1, 1, c])?;
    let mut x = image.reserve(device)?;
    let mut t = time.reserve(device)?;
    let bias: Vec<_> = (0..c).map(|i| (i % 37) as f32 / 19. - 1.).collect();
    let projected = Tensor::input(&time).add(&Tensor::constant([c], &bias)?)?;
    let conditioned = Tensor::input(&image).add(&projected.reshape([1, c, 1, 1])?)?;
    let hand = unsafe { tensil_metal_view_pipeline() };
    let generated = ViewPlan::new(4)?.pipeline.as_ptr();
    assert_ne!(hand, generated);
    for view in [hand, generated] {
        let stock = view == hand;
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let out = outputs.request(&conditioned);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let mut y = out.reserve(device)?;
        for [h, w] in [[64, 64], [5, 9]] {
            let shape = [2, c, h, w];
            let sample = |i: usize| (i * 37 % 521) as f32 / 31. - 8.;
            let step = |i: usize| ((i * 17 + w) % 127) as f32 / 23. - 3.;
            x.fill(shape, sample)?;
            t.fill([1, 1, c], step)?;
            plan.run(&mut ws, (&x, &t), [out.bind(&mut y)])?;
            assert!(unsafe { tensil_metal_test_views_points(stock, view, 1, 2) });
            assert_eq!(y.shape(), Some(shape));
            for (i, v) in y.read()?.iter().enumerate() {
                let channel = i / (h * w) % c;
                let expected = sample(i) + (step(channel) + bias[channel]);
                assert_eq!(v.to_bits(), expected.to_bits(), "{shape:?} at {i}");
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_decoder_input_matches_stock() -> Result<()> {
    use crate::{conv2d_into, Conv2d, Device, Input, Outputs, Tensor, TensorView};
    let device = Device::Metal;
    let shape = [1, 4, 6, 10];
    let filter = [4, 4, 1, 1];
    let weights: Vec<_> = (0..16).map(|i| (i * 7 % 17) as f32 / 9. - 1.).collect();
    let bias = [0.125, -0.75, 0.3, -0.2];
    let slot = Input::new(shape)?;
    let mut x = slot.reserve(device)?;
    let scaled = Tensor::input(&slot).div(&Tensor::constant([1], &[0.18215])?)?;
    let projected = scaled
        .conv2d(&Tensor::constant(filter, &weights)?, Conv2d::default())?
        .add(&Tensor::constant([4, 1, 1], &bias)?)?;
    for stock in [true, false] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let raw = outputs.request(&scaled);
        let out = outputs.request(&projected);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let mut a = raw.reserve(device)?;
        let mut y = out.reserve(device)?;
        for seed in [0, 113] {
            let sample = |i: usize| ((i * 37 + seed) % 251) as f32 / 31. - 4.;
            x.fill(shape, sample)?;
            plan.run(&mut ws, &x, [raw.bind(&mut a), out.bind(&mut y)])?;
            assert!(unsafe { tensil_metal_test_conv(stock, 0, 2, false) });
            assert_eq!(a.shape(), Some(shape));
            assert_eq!(y.shape(), Some(shape));
            let (a, y) = (a.read()?, y.read()?);
            let values: Vec<_> = (0..shape.iter().product())
                .map(|i| sample(i) / 0.18215)
                .collect();
            let mut expected = vec![0.; values.len()];
            conv2d_into(
                &TensorView::view(&values, shape)?,
                &TensorView::view(&weights, filter)?,
                Conv2d::default(),
                &mut expected,
            )?;
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(a[i].to_bits(), values[i].to_bits(), "latent {i}");
                assert_eq!(
                    y[i].to_bits(),
                    (v + bias[i / (shape[2] * shape[3])]).to_bits(),
                    "projection {i}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_shortcut_matches_stock() -> Result<()> {
    use crate::{Conv2d, Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let shape = [1, 64, 12, 20];
    let target = [1, 32, 12, 20];
    let plane = shape[2] * shape[3];
    let weights: Vec<_> = (0..32 * 64)
        .map(|i| (i * 37 % 251) as f32 / 127. - 1.)
        .collect();
    let bias: Vec<_> = (0..32).map(|i| i as f32 / 17. - 1.).collect();
    let input = Input::new(shape)?;
    let residual = Input::new(target)?;
    let mut x = input.reserve(device)?;
    let mut r = residual.reserve(device)?;
    let shortcut = Tensor::input(&input)
        .conv2d(
            &Tensor::constant([32, 64, 1, 1], &weights)?,
            Conv2d::default(),
        )?
        .add(&Tensor::constant([32, 1, 1], &bias)?)?;
    let block = shortcut.add(&Tensor::input(&residual))?;
    for stock in [true, false] {
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let raw = outputs.request(&shortcut);
        let out = outputs.request(&block);
        STOCK_COPY.set(stock);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let mut a = raw.reserve(device)?;
        let mut y = out.reserve(device)?;
        for seed in [0, 113] {
            let sample = |i: usize| ((i * 19 + seed) % 521) as f32 / 73. - 3.;
            let delta = |i: usize| ((i * 13 + seed) % 127) as f32 / 31. - 2.;
            x.fill(shape, sample)?;
            r.fill(target, delta)?;
            plan.run(&mut ws, (&x, &r), [raw.bind(&mut a), out.bind(&mut y)])?;
            assert!(unsafe { tensil_metal_test_conv(stock, 0, 2, false) });
            assert_eq!(a.shape(), Some(target));
            assert_eq!(y.shape(), Some(target));
            let (a, y) = (a.read()?, y.read()?);
            for (o, row) in weights.chunks_exact(64).enumerate() {
                for p in 0..plane {
                    let mut sum = 0.;
                    for (c, &w) in row.iter().enumerate() {
                        sum += sample(c * plane + p) * w;
                    }
                    let i = o * plane + p;
                    let projected = sum + bias[o];
                    assert_eq!(a[i].to_bits(), projected.to_bits(), "shortcut {i}");
                    assert_eq!(
                        y[i].to_bits(),
                        (projected + delta(i)).to_bits(),
                        "block {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_padded_conv_matches_stock() -> Result<()> {
    use crate::{conv2d_into, Conv2d, Device, Input, Outputs, Tensor, TensorView};
    let device = Device::Metal;
    for (shape, channels, stride, pair) in [
        ([1usize, 4, 5, 9], 4, 2, false),
        ([2, 8, 64, 64], 8, 2, false),
        ([1, 4, 6, 10], 64, 1, false),
        ([1, 32, 12, 20], 3, 1, false),
        ([1, 4, 6, 10], 320, 1, true),
    ] {
        let [n, c, h, w] = shape;
        let params = Conv2d {
            stride: [stride; 2],
            padding: [[1; 2]; 2],
            ..Conv2d::default()
        };
        let filter = [channels, c, 3, 3];
        let values: Vec<_> = (0..n * c * h * w)
            .map(|i| (i * 37 % 251) as f32 / 31. - 4.)
            .collect();
        let weights: Vec<_> = (0..channels * c * 9)
            .map(|i| (i * 73 % 331) as f32 / 166. - 1.)
            .collect();
        let bias: Vec<_> = (0..channels).map(|i| i as f32 / 7. - 1.).collect();
        let plane = h.div_ceil(stride) * w.div_ceil(stride);
        let mut expected = vec![0.; n * channels * plane];
        let mut dims = conv2d_into(
            &TensorView::view(&values, shape)?,
            &TensorView::view(&weights, filter)?,
            params,
            &mut expected,
        )?
        .shape();
        let slot = Input::new(shape)?;
        let mut x = slot.reserve(device)?;
        x.fill(shape, |i| values[i])?;
        let mut input = Tensor::input(&slot);
        if pair {
            input = Tensor::concat(&[&input, &input], 0)?;
            dims[0] *= 2;
            expected.extend_from_within(..);
        }
        let conv = input.conv2d(&Tensor::constant_owned(filter, weights)?, params)?;
        let biased = conv.add(&Tensor::constant([channels, 1, 1], &bias)?)?;
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let raw = outputs.request(&conv);
            let out = outputs.request(&biased);
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let mut a = raw.reserve(device)?;
            let mut b = out.reserve(device)?;
            plan?.run(&mut ws, &x, [raw.bind(&mut a), out.bind(&mut b)])?;
            // A single image can add one bias per plane without a broadcast view.
            assert!(unsafe { tensil_metal_test_conv(stock, u32::from(dims[0] > 1), 1, pair) });
            assert_eq!(a.shape(), Some(dims));
            assert_eq!(b.shape(), Some(dims));
            let (a, b) = (a.read()?, b.read()?);
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(a[i].to_bits(), v.to_bits(), "conv {dims:?} at {i}");
                assert_eq!(
                    b[i].to_bits(),
                    (v + bias[i / plane % channels]).to_bits(),
                    "bias {dims:?} at {i}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl, tensil_metal_test_hooks))]
#[test]
fn generated_diffusion_upsample_matches_stock() -> Result<()> {
    use crate::{Conv2d, Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let batch = Dim::dynamic(1..=2)?;
    for (c, h, w, side) in [(3, 5, 7, 2), (32, 16, 16, 32), (64, 3, 5, 32)] {
        let x = Input::new((batch, c, h, w))?;
        let skip = Input::new((batch, side, 2 * h, 2 * w))?;
        let mut xb = x.reserve(device)?;
        let mut sb = skip.reserve(device)?;
        let up = Tensor::input(&x).repeat_interleave([1, 1, 2, 2])?;
        let weights = (0..c * c * 9).map(|i| (i % 37) as f32 / 19. - 1.).collect();
        let conv = up.conv2d(
            &Tensor::constant_owned([c, c, 3, 3], weights)?,
            Conv2d {
                padding: [[1; 2]; 2],
                ..Conv2d::default()
            },
        )?;
        let bias: Vec<_> = (0..c).map(|i| i as f32 / 7. - 1.).collect();
        let biased = conv.add(&Tensor::constant([c, 1, 1], &bias)?)?;
        let joined = Tensor::concat(&[&biased, &Tensor::input(&skip)], 1)?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let resized = outputs.request(&up);
            let raw = outputs.request(&conv);
            let out = outputs.request(&joined);
            STOCK_COPY.set(stock);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut a = resized.reserve(device)?;
            let mut b = raw.reserve(device)?;
            let mut y = out.reserve(device)?;
            let mut bits = Vec::new();
            for n in [2, 1] {
                let sample = |i: usize| ((i * 13 + n) % 103) as f32 / 31. - 2.;
                let extra =
                    |i: usize| f32::from_bits((i as u32 + n as u32).wrapping_mul(0x9e3779b1));
                xb.fill([n, c, h, w], sample)?;
                sb.fill([n, side, 2 * h, 2 * w], extra)?;
                plan.run(
                    &mut ws,
                    [x.bind(&xb), skip.bind(&sb)],
                    [resized.bind(&mut a), raw.bind(&mut b), out.bind(&mut y)],
                )?;
                assert!(unsafe { tensil_metal_test_conv(stock, 2, 1, true) });
                assert_eq!(a.shape(), Some([n, c, 2 * h, 2 * w]));
                assert_eq!(b.shape(), a.shape());
                assert_eq!(y.shape(), Some([n, c + side, 2 * h, 2 * w]));
                for (i, &v) in a.read()?.iter().enumerate() {
                    let src = i / (4 * w) * w + i % (2 * w) / 2;
                    assert_eq!(v.to_bits(), sample(src).to_bits());
                }
                let area = 4 * h * w;
                let raw = b.read()?;
                for (batch, row) in y.read()?.chunks_exact((c + side) * area).enumerate() {
                    for (i, &v) in row[..c * area].iter().enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            (raw[batch * c * area + i] + bias[i / area]).to_bits()
                        );
                    }
                    for (i, &v) in row[c * area..].iter().enumerate() {
                        assert_eq!(v.to_bits(), extra(batch * side * area + i).to_bits());
                    }
                }
                bits.extend(raw.iter().map(|v| v.to_bits()));
            }
            runs.push(bits);
        }
        assert!(runs[0] == runs[1], "conv bits differ for {c}×{h}×{w}");
    }
    Ok(())
}

// Every cast between the five element types, and plain copies of each width, against the stock
// strided_copy. F32 sources hold NaN, ±inf, -0, values past each integer range and fractions.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_strided_copy_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Element, Input, Outputs, Tensor};
    fn casts<T: Element + Copy>(value: impl Fn(u32) -> T) -> Result<()> {
        let device = Device::Metal;
        let x = Input::<2, T>::new((Dim::dynamic(1..=40)?, 3))?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let t = Tensor::input(&x);
            let ys = (
                outputs.request(&t.cast::<f32>()),
                outputs.request(&t.cast::<u32>()),
                outputs.request(&t.cast::<i32>()),
                outputs.request(&t.cast::<u16>()),
                outputs.request(&t.cast::<u8>()),
            );
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut xb = x.reserve(device)?;
            let mut bufs = (
                ys.0.reserve(device)?,
                ys.1.reserve(device)?,
                ys.2.reserve(device)?,
                ys.3.reserve(device)?,
                ys.4.reserve(device)?,
            );
            let mut got = Vec::new();
            for n in [40usize, 1, 17] {
                xb.fill([n, 3], |i| value((i + 5 * n) as u32))?;
                plan.run(
                    &mut ws,
                    [x.bind(&xb)],
                    [
                        ys.0.bind(&mut bufs.0),
                        ys.1.bind(&mut bufs.1),
                        ys.2.bind(&mut bufs.2),
                        ys.3.bind(&mut bufs.3),
                        ys.4.bind(&mut bufs.4),
                    ],
                )?;
                got.push(
                    bufs.0
                        .read()?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
                got.push(bufs.1.read()?.to_vec());
                got.push(bufs.2.read()?.iter().map(|&v| v as u32).collect());
                got.push(bufs.3.read()?.iter().map(|&v| v.into()).collect());
                got.push(bufs.4.read()?.iter().map(|&v| v.into()).collect());
            }
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1], "from {}", std::any::type_name::<T>());
        Ok(())
    }
    let floats = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.,
        0.5,
        -0.5,
        255.9,
        256.,
        65535.5,
        65536.,
        -2147483904.,
        2147483648.,
        4294967296.,
        3e9,
        -3e9,
        1e-40,
        7.75,
        -7.75,
        123456.7,
    ];
    casts(|i| floats[i as usize % floats.len()])?;
    casts(|i| i.wrapping_mul(2654435761))?;
    casts(|i| i.wrapping_mul(2654435761) as i32)?;
    casts(|i| i.wrapping_mul(40503) as u16)?;
    casts(|i| i.wrapping_mul(157) as u8)
}

// Every scan operation and mode against the stock kernel. Subnormals, values near 2^-100 and products
// that land in the subnormal range take the stock helpers' slow paths, and NaN, ±inf and -0 their edges.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_scan_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Scan::*, ScanMode::*, Tensor};
    let device = Device::Metal;
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.,
        0.,
        1e-40,
        -3e-41,
        7e-39,
        f32::MIN_POSITIVE,
        f32::from_bits(0x0d800000),
        -f32::from_bits(0x0d7fffff),
        3e-20,
        -2.5e-20,
        1e30,
        -1e30,
        88.5,
        -90.,
    ];
    let x = Input::new((Dim::dynamic(1..=8)?, 37))?;
    let mut seed = 0x853c49e6748fea9bu64;
    let mut data = Vec::new();
    for i in 0..8 * 37 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        data.push(match seed % 4 {
            0 => special[i % special.len()],
            1 => f32::from_bits((seed >> 32) as u32 & 0x80ffffff),
            _ => ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.,
        });
    }
    // A reverse LogAddExp reaches the d < -80 tail with a near-subnormal maximum only here, where a
    // flushed exp(-95) loses about 3,940 units of the sum.
    data[6 * 37 + 35] = -95.;
    data[6 * 37 + 36] = f32::from_bits(0x00a00000);
    for mode in [
        ForwardInclusive,
        ForwardExclusive,
        ReverseInclusive,
        ReverseExclusive,
    ] {
        for op in [Sum, Product, Minimum, Maximum, LogAddExp] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let y = outputs.request(&Tensor::input(&x).scan(1, op, mode)?);
                let plan = outputs.prepare(&mut ws);
                STOCK_COPY.set(false);
                let plan = plan?;
                let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
                let mut got = Vec::new();
                for n in [8, 1, 5] {
                    xb.fill([n, 37], |i| data[i + 37 * (8 - n)])?;
                    plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                    got.push(yb.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                }
                runs.push(got);
            }
            assert_eq!(runs[0], runs[1], "{op:?} {mode:?}");
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_unique_counts_match_stock() -> Result<()> {
    use crate::{Device, RowInput, RowProgram};
    let device = Device::Metal;
    for width in [1, 31, 32, 33, 65, 257] {
        let slot = RowInput::matrix(1..=5, width)?;
        let counts = RowProgram::new(&slot)?.unique(1, -1.)?.1;
        let mut x = device.reserve_io(5 * width)?;
        let mut y = device.reserve_io::<u32>(5)?;
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            STOCK_COPY.set(stock);
            let plan = counts.prepare(&mut ws, usize::MAX);
            STOCK_COPY.set(false);
            let plan = plan?;
            for rows in [5, 1, 4] {
                x.fill(rows * width, |i| {
                    let col = i % width;
                    match i / width {
                        0 => f32::from_bits(col as u32),
                        1 => [0., -0.][col % 2],
                        2 => f32::NAN,
                        3 => (col / 32) as f32,
                        _ => (col / 33) as f32,
                    }
                })?;
                y.fill(rows, |_| 0)?;
                plan.run_into(&mut ws, &x, &mut y)?;
                let n = width as u32;
                let expected = [n, 1, n, n.div_ceil(32), n.div_ceil(33)];
                assert_eq!(y.read()?, &expected[..rows], "width {width}, stock {stock}");
            }
        }
    }
    Ok(())
}

// Argsort both ways against the stock kernel, on rows full of ties, NaNs, -0 beside +0 and subnormals,
// whose order Metal float compares can lose.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_argsort_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let device = Device::Metal;
    let values = [
        f32::NAN,
        -f32::NAN,
        0.,
        -0.,
        1e-40,
        -1e-40,
        2e-40,
        1.,
        1.,
        -1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        3.5,
        3.5,
        -2.,
        1e-45,
    ];
    for width in [
        1, 7, 8, 9, 29, 32, 33, 64, 65, 129, 256, 257, 513, 1024, 1025,
    ] {
        let x = Input::new((Dim::dynamic(1..=6)?, width))?;
        for descending in [false, true] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let y = outputs.request(&Tensor::input(&x).argsort(1, descending)?);
                let plan = outputs.prepare(&mut ws);
                STOCK_COPY.set(false);
                let plan = plan?;
                let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
                let mut got = Vec::new();
                for n in [6, 1, 4] {
                    xb.fill([n, width], |i| {
                        values[(i * 7 + i / width * 3 + n) % values.len()]
                    })?;
                    plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                    got.push(yb.read()?.to_vec());
                }
                runs.push(got);
            }
            assert_eq!(runs[0], runs[1], "width {width}, descending {descending}");
        }
    }
    Ok(())
}

// All 14 row reductions against the stock kernel. Rows mix NaN, ±inf, ±0 and subnormals, or hold a large
// mean with a tiny spread, where variance needs its anchor and its compensated mean.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_reductions_match_the_stock_kernel() -> Result<()> {
    use crate::{Device, Reduce::*, RowInput, RowProgram};
    const W: usize = 37;
    let device = Device::Metal;
    let slot = RowInput::matrix(1..=8, W)?;
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.,
        0.,
        1e-40,
        -3e-41,
        3e-20,
        1e30,
        -1e30,
    ];
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut data = Vec::new();
    for r in 0..8 {
        for i in 0..W {
            let s = next();
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            data.push(match r {
                0 => special[i % special.len()],
                1 => f32::from_bits((s >> 32) as u32 & 0x80ffffff),
                2 => 16777216. + (s % 7) as f32,
                3 => (u - 0.5) * 1e-38,
                4 if i == 20 => f32::NAN,
                4 => {
                    if i % 9 == 0 {
                        0.
                    } else {
                        (u - 0.5) * 8.
                    }
                }
                5 => 3.3 + u * 1e-6,
                6 => 3e38 * (u + 0.1),
                _ => 1e4 + u * 1e-2,
            });
        }
    }
    let bytes: Vec<u8> = data
        .iter()
        .enumerate()
        .map(|(i, v)| if i / W == 2 { 1 } else { v.to_bits() as u8 & 3 })
        .collect();
    fn compare<T: crate::Element + Copy>(
        what: &str,
        program: impl Fn() -> Result<RowProgram<T, f32>>,
        x: &crate::IoBuffer<1, f32>,
        key: impl Fn(&T) -> u32,
    ) -> Result<()> {
        let device = Device::Metal;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let plan = program().and_then(|p| p.prepare(&mut ws, usize::MAX));
            STOCK_COPY.set(false);
            let mut y = device.reserve_io(8)?;
            plan?.run_into(&mut ws, x, &mut y)?;
            runs.push(y.read()?.iter().map(&key).collect::<Vec<_>>());
        }
        assert_eq!(runs[0], runs[1], "{what}");
        Ok(())
    }
    let mut x = device.reserve_io(8 * W)?;
    x.fill(8 * W, |i| data[i])?;
    let row = || RowProgram::new(&slot);
    for op in [
        Sum, Product, Minimum, Maximum, LogSumExp, Mean, Variance, StdDev,
    ] {
        compare(
            &format!("{op:?}"),
            || Ok(row()?.reduce(op)),
            &x,
            |v: &f32| v.to_bits(),
        )?;
    }
    compare("median", || row()?.median(), &x, |v: &f32| v.to_bits())?;
    compare("argmin", || Ok(row()?.argmin()), &x, |&v: &u32| v)?;
    compare("argmax", || Ok(row()?.argmax()), &x, |&v: &u32| v)?;
    compare("count", || Ok(row()?.count_nonzero()), &x, |&v: &u32| v)?;
    let mut masks = device.reserve_io(8 * W)?;
    masks.fill(8 * W, |i| bytes[i])?;
    for (name, all) in [("all", true), ("any", false)] {
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mask = RowProgram::<u8>::typed(&slot)?;
            let plan = if all { mask.all() } else { mask.any() }.prepare(&mut ws, 0);
            STOCK_COPY.set(false);
            let mut y = device.reserve_io(8)?;
            plan?.run_into(&mut ws, &masks, &mut y)?;
            runs.push(y.read()?.to_vec());
        }
        assert_eq!(runs[0], runs[1], "{name}");
    }
    Ok(())
}

// Every generic pointwise op against the stock kernel, on rows holding NaNs of both signs, ±0, subnormals,
// ±inf, values either side of ±1, inside the expm1 series and past -80, ±0 ties, and full-width and
// column-broadcast operands.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_pointwise_matches_the_stock_kernel() -> Result<()> {
    use crate::{
        Binary, Bitwise, Classify, Comparison, Device, Dim, Input, Logical, Outputs, RowInput,
        RowProgram, Tensor, Unary,
    };
    let device = Device::Metal;
    #[rustfmt::skip]
    let values = [
        f32::NAN, -f32::NAN, 0., -0., 1e-40, -1e-40, 1e-45, f32::INFINITY, f32::NEG_INFINITY, 1., -1.,
        0.5, -0.5, 2.25, -3.75, 0.999, -0.9999999, 1e-8, -80.5, 85., 100., 1e30, -7.25, 3., 0.1, -0.06,
    ];
    let slot = RowInput::matrix(1..=4, 16)?;
    let other = RowInput::matrix(1..=4, 16)?;
    let column = RowInput::matrix(1..=4, 1)?;
    let third = RowInput::matrix(1..=4, 16)?;
    let mut x = device.reserve_io(64)?;
    x.fill(64, |i| values[(i * 7 + i / 16) % values.len()])?;
    let mut y = device.reserve_io(64)?;
    y.fill(64, |i| match (i * 7 + i / 16) % values.len() {
        2 => -0.,
        3 => 0.,
        _ => values[(i * 11 + 5) % values.len()],
    })?;
    let mut z = device.reserve_io(64)?;
    z.fill(64, |i| values[(i * 5 + 3) % values.len()])?;
    let mut col = device.reserve_io(4)?;
    col.fill(4, |i| [2.5f32, -0., 0.75, -3.][i])?;
    let mut bytes = device.reserve_io(64)?;
    bytes.fill(64, |i| [0u8, 1, 2, 0, 255][(i * 3 + i / 16) % 5])?;
    let mut flags = device.reserve_io(64)?;
    flags.fill(64, |i| [1u8, 0, 0, 7][(i * 5 + 1) % 4])?;
    let mut words = device.reserve_io(64)?;
    words.fill(64, |i| (i as u32).wrapping_mul(0x9e37_79b1))?;
    let mut shifts = device.reserve_io(64)?;
    shifts.fill(64, |i| [0u32, 1, 5, 31, 32, 33, 200, 7][i % 8])?;
    let mut halves = device.reserve_io(64)?;
    halves.fill(64, |i| (i as u16).wrapping_mul(0x9e37))?;
    let mut halves2 = device.reserve_io(64)?;
    halves2.fill(64, |i| (i as u16).wrapping_mul(0x4f1b) ^ 0x8000)?;
    macro_rules! case {
        ($what:expr, $prog:expr, [$($b:expr),*], $out:ty, $key:expr) => {{
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace()?;
                let plan = (|| -> Result<_> { $prog?.prepare(&mut ws, usize::MAX) })();
                STOCK_COPY.set(false);
                let plan = plan?;
                let mut out = device.reserve_io::<$out>(64)?;
                plan.run_bound_into(&mut ws, [$($b),*], &mut out)?;
                runs.push(out.read()?.iter().map($key).collect::<Vec<u32>>());
            }
            assert_eq!(runs[0], runs[1], "{}", $what);
        }};
    }
    let row = || RowProgram::new(&slot);
    let f = |v: &f32| v.to_bits();
    let byte = |&v: &u8| u32::from(v);
    let xb = slot.bind_arg(&x);
    for op in [
        Unary::Exp,
        Unary::Sin,
        Unary::Cos,
        Unary::Silu,
        Unary::Gelu,
        Unary::Abs,
        Unary::Ceil,
        Unary::Floor,
        Unary::Round,
        Unary::Trunc,
        Unary::Sign,
        Unary::Neg,
        Unary::Reciprocal,
        Unary::Sqrt,
        Unary::Rsqrt,
        Unary::Square,
        Unary::Expm1,
        Unary::Log,
        Unary::Log1p,
        Unary::Tan,
        Unary::Sinh,
        Unary::Cosh,
        Unary::Tanh,
        Unary::Asin,
        Unary::Acos,
        Unary::Atan,
        Unary::Asinh,
        Unary::Acosh,
        Unary::Atanh,
        Unary::Erf,
        Unary::ErfInv,
        Unary::Sigmoid,
        Unary::NanToNum,
        Unary::Relu,
        Unary::GeluTanh,
        Unary::GeluQuick,
        Unary::Step,
        Unary::Elu,
        Unary::HardSigmoid,
        Unary::HardSwish,
        Unary::Softplus,
    ] {
        case!(
            format!("{op:?}"),
            Ok::<_, crate::Error>(row()?.unary(op)),
            [xb],
            f32,
            f
        );
    }
    case!(
        "nan_to_num",
        Ok::<_, crate::Error>(row()?.nan_to_num(1.5, 7., -7.)),
        [xb],
        f32,
        f
    );
    case!(
        "leaky_relu",
        Ok::<_, crate::Error>(row()?.leaky_relu(0.1)),
        [xb],
        f32,
        f
    );
    case!(
        "xielu",
        Ok::<_, crate::Error>(row()?.xielu(0.8, 0.8, 0.5, -1e-6)),
        [xb],
        f32,
        f
    );
    let pair = [xb, other.bind_arg(&y)];
    for op in [
        Binary::Add,
        Binary::Sub,
        Binary::Mul,
        Binary::Div,
        Binary::FloorDiv,
        Binary::Remainder,
        Binary::Pow,
        Binary::Maximum,
        Binary::Minimum,
        Binary::Atan2,
        Binary::LogAddExp,
    ] {
        case!(
            format!("{op:?}"),
            row()?.binary(op, &other),
            [pair[0], pair[1]],
            f32,
            f
        );
        let b = [xb, column.bind_arg(&col)];
        case!(
            format!("{op:?} by column"),
            row()?.binary(op, &column),
            [b[0], b[1]],
            f32,
            f
        );
    }
    let three = [xb, other.bind_arg(&y), third.bind_arg(&z)];
    case!(
        "clip",
        row()?.clip(&other, &third),
        [three[0], three[1], three[2]],
        f32,
        f
    );
    case!(
        "clamped_swiglu",
        row()?.clamped_swiglu(&other, 7., 1.702, 1.),
        [pair[0], pair[1]],
        f32,
        f
    );
    for op in [
        Comparison::Equal,
        Comparison::NotEqual,
        Comparison::Less,
        Comparison::LessEqual,
        Comparison::Greater,
        Comparison::GreaterEqual,
    ] {
        case!(
            format!("{op:?}"),
            row()?.compare(op, &other),
            [pair[0], pair[1]],
            u8,
            byte
        );
    }
    for nan in [false, true] {
        case!(
            format!("is_close {nan}"),
            row()?.is_close(&other, 1e-3, 1e-30, nan),
            [pair[0], pair[1]],
            u8,
            byte
        );
    }
    for op in [
        Classify::IsNan,
        Classify::IsInf,
        Classify::IsFinite,
        Classify::IsNegInf,
        Classify::IsPosInf,
    ] {
        case!(
            format!("{op:?}"),
            Ok::<_, crate::Error>(row()?.classify(op)),
            [xb],
            u8,
            byte
        );
    }
    let mask = || RowProgram::<u8>::typed(&slot);
    let logic = [slot.bind_arg(&bytes), other.bind_arg(&flags)];
    for op in [Logical::And, Logical::Or, Logical::Xor] {
        case!(
            format!("{op:?}"),
            mask()?.logical(op, &other),
            [logic[0], logic[1]],
            u8,
            byte
        );
    }
    case!(
        "not",
        Ok::<_, crate::Error>(mask()?.logical_not()),
        [logic[0]],
        u8,
        byte
    );
    let word = || RowProgram::<u32>::typed(&slot);
    let bits = [slot.bind_arg(&words), other.bind_arg(&shifts)];
    for op in [
        Bitwise::And,
        Bitwise::Or,
        Bitwise::Xor,
        Bitwise::LeftShift,
        Bitwise::RightShift,
    ] {
        case!(
            format!("{op:?}"),
            word()?.bitwise(op, &other),
            [bits[0], bits[1]],
            u32,
            |&v| v
        );
    }
    case!(
        "invert",
        Ok::<_, crate::Error>(word()?.bitwise_not()),
        [bits[0]],
        u32,
        |&v| v
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&y),
        third.bind_arg(&z),
    ];
    case!(
        "select f32",
        mask()?.select::<f32>(&other, &third),
        [pick[0], pick[1], pick[2]],
        f32,
        f
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&y),
        column.bind_arg(&col),
    ];
    case!(
        "select f32 by column",
        mask()?.select::<f32>(&other, &column),
        [pick[0], pick[1], pick[2]],
        f32,
        f
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&halves),
        third.bind_arg(&halves2),
    ];
    case!(
        "select u16",
        mask()?.select::<u16>(&other, &third),
        [pick[0], pick[1], pick[2]],
        u16,
        |&v: &u16| v.into()
    );
    let pick = [
        slot.bind_arg(&flags),
        other.bind_arg(&bytes),
        third.bind_arg(&flags),
    ];
    case!(
        "select u8",
        mask()?.select::<u8>(&other, &third),
        [pick[0], pick[1], pick[2]],
        u8,
        byte
    );
    // These six reach the generic kernel only with an operand broadcast across a dynamic width; otherwise
    // they take the generated broadcast kernel in both arms.
    let (rows, width) = (Dim::dynamic(1..=4)?, Dim::dynamic(1..=16)?);
    let lhs = Input::new((rows, width))?;
    for rhs in [Input::new((rows, 1))?, Input::new((1, width))?] {
        for op in [
            Binary::Add,
            Binary::Sub,
            Binary::Mul,
            Binary::Div,
            Binary::Maximum,
            Binary::Minimum,
        ] {
            let value = Tensor::input(&lhs).binary(op, &Tensor::input(&rhs))?;
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let out = outputs.request(&value);
                let plan = outputs.prepare(&mut ws);
                STOCK_COPY.set(false);
                let plan = plan?;
                let (mut lb, mut rb) = (lhs.reserve(device)?, rhs.reserve(device)?);
                let mut ob = out.reserve(device)?;
                let mut got = Vec::new();
                for (n, w) in [(4, 16), (3, 9)] {
                    lb.fill([n, w], |i| values[(i * 7 + i / w) % values.len()])?;
                    let shape = if rhs.dims()[1] == 1.into() {
                        [n, 1]
                    } else {
                        [1, w]
                    };
                    rb.fill(shape, |i| {
                        [-0., 0., f32::NAN, 1e-40, 2.25, -3.75, 0.5, 1e30][i % 8]
                    })?;
                    plan.run(&mut ws, [lhs.bind(&lb), rhs.bind(&rb)], [out.bind(&mut ob)])?;
                    got.push(ob.read()?.iter().map(f).collect::<Vec<_>>());
                }
                runs.push(got);
            }
            assert_eq!(runs[0], runs[1], "{op:?} broadcast across a dynamic width");
        }
    }
    let scores = Input::new((Dim::dynamic(1..=4)?, 16))?;
    let t = Tensor::input(&scores);
    for (what, value) in [
        ("scale", &t * 0.37),
        ("mask_causal", t.mask_causal()?),
        ("mask_window", t.mask_window(3)?),
    ] {
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let out = outputs.request(&value);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut sb, mut ob) = (scores.reserve(device)?, out.reserve(device)?);
            let mut got = Vec::new();
            for n in [4, 1, 3] {
                sb.fill([n, 16], |i| values[(i * 7 + n) % values.len()])?;
                plan.run(&mut ws, [scores.bind(&sb)], [out.bind(&mut ob)])?;
                got.push(ob.read()?.iter().map(f).collect::<Vec<_>>());
            }
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1], "{what}");
    }
    Ok(())
}

// The simdgroup-matrix BF16 GEMM against the stock kernels in a BF16-input workspace: plain, residual and
// joined three-way projections of an input that another output also reads (FP32 x rounded in the kernel),
// the 1536-to-8960 SwiGLU MLP, and residual, joined and MLP projections of an RMSNorm-with-gain output
// that the plan stages as BF16, at row counts that take the split-K and full tiles with row tails. Inputs
// include ties between BF16 neighbours and ±0.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_bf16_gemm_matches_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor, WorkingPrecision};
    let device = Device::Metal;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 9) as u32;
    let dense = |n: usize, k: usize, seed: usize| {
        let data = (0..n * k)
            .map(|i| {
                (0x3c00 + (hash(i, seed) % 0x700)) as u16 | (hash(i, seed + 1) & 0x8000) as u16
            })
            .collect();
        Linear::dense_bf16([n, k], data)
    };
    let value = |i: usize, k: usize| match hash(i, 3) % 9 {
        0 => -0.,
        1 => 1. + 1. / 256.,
        2 => -3. - 3. / 128.,
        3 if i / k % 13 == 5 => 3e30,
        j => (hash(i, 4) % 2001) as f32 * 0.013 - 13. + j as f32,
    };
    macro_rules! check {
        ($what:expr, $xs:expr, $rs:expr, [$($v:expr),+], $counts:expr) => {{
            let (xs, rs): (&Input<2>, Option<&Input<2>>) = ($xs, $rs);
            let k = xs.dims()[1].max();
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace_with(WorkingPrecision::Bf16Inputs)?;
                let mut outputs = Outputs::new();
                let outs = [$(outputs.request(&$v)),+];
                let plan = outputs.prepare(&mut ws);
                STOCK_COPY.set(false);
                let plan = plan?;
                let mut xb = xs.reserve(device)?;
                let mut rb = rs.map(|r| r.reserve(device)).transpose()?;
                let mut obs = outs.each_ref().map(|o| o.reserve(device));
                let mut got = Vec::new();
                for n in $counts {
                    xb.fill([n, k], |i| value(i, k))?;
                    let mut dests = obs.iter_mut();
                    let dests = outs.each_ref().map(|o| {
                        let buf = dests.next().unwrap().as_mut().unwrap();
                        o.bind(buf)
                    });
                    match (rs, rb.as_mut()) {
                        (Some(r), Some(b)) => {
                            let w = r.dims()[1].max();
                            b.fill([n, w], |i| (hash(i, 5) % 97) as f32 * 0.5 - 24.)?;
                            plan.run(&mut ws, [xs.bind(&xb), r.bind(b)], dests)?
                        }
                        _ => plan.run(&mut ws, [xs.bind(&xb)], dests)?,
                    }
                    for o in obs.iter_mut() {
                        let o = o.as_mut().unwrap();
                        got.push(o.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                    }
                }
                runs.push(got);
            }
            assert_eq!(runs[0], runs[1], "{}", $what);
        }};
    }
    let (w, w64, w128) = (dense(192, 128, 1)?, dense(64, 128, 7)?, dense(128, 128, 9)?);
    let rows = Dim::dynamic(1..=104)?;
    let (xs, rs) = (Input::new((rows, 128))?, Input::new((rows, 192))?);
    let (x, r) = (Tensor::input(&xs), Tensor::input(&rs));
    let counts = [40, 104, 33];
    check!("plain", &xs, None, [x.project(&w)?, &x * 2.], counts);
    check!(
        "residual",
        &xs,
        Some(&rs),
        [(&x.project(&w)? + &r)?, &x * 2.],
        counts
    );
    check!(
        "multi",
        &xs,
        None,
        [x.project(&w)?, x.project(&w64)?, x.project(&w128)?, &x * 2.],
        counts
    );
    let (gate, up, down) = (
        dense(8960, 1536, 11)?,
        dense(8960, 1536, 13)?,
        dense(1536, 8960, 15)?,
    );
    let hs = Input::new((Dim::dynamic(1..=72)?, 1536))?;
    let h = Tensor::input(&hs);
    let mlp = |h: &Tensor<2>| -> Result<Tensor<2>> {
        (&h.project(&gate)?.silu() * &h.project(&up)?)?.project(&down)
    };
    check!("SwiGLU", &hs, None, [mlp(&h)?, &h * 2.], [40, 72]);
    // RMSNorm times a gain is the value the plan stages as BF16 when only GEMMs read it.
    let gain = (0..1536).map(|i| 0.5 + (i % 7) as f32 * 0.125).collect();
    let normed = (&h.rms_norm(1, 1e-6)? * &Tensor::constant_owned([1536], gain)?)?;
    let (wo, wk, wv) = (
        dense(1536, 1536, 17)?,
        dense(256, 1536, 19)?,
        dense(256, 1536, 21)?,
    );
    check!(
        "BF16 x residual",
        &hs,
        None,
        [(&h + &normed.project(&wo)?)?],
        [40, 72]
    );
    check!(
        "BF16 x multi",
        &hs,
        None,
        [
            normed.project(&wo)?,
            normed.project(&wk)?,
            normed.project(&wv)?
        ],
        [40, 72]
    );
    check!(
        "BF16 x SwiGLU",
        &hs,
        None,
        [(&h + &mlp(&normed)?)?],
        [40, 72]
    );
    Ok(())
}

// The expert-bank projection against the stock kernel: FP32 and MXFP4 banks (every E2M1 code, scales either
// side of one), a shared input row and one per route, checked IDs with one past the bank, and proven IDs.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_bank_projection_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, IndexedLinear, Linear, MxFp4, RowInput, RowProgram};
    let device = Device::Metal;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let dense = IndexedLinear::prepare(
        (0..3)
            .map(|e| {
                let data = (0..5 * 64)
                    .map(|i| match hash(i, e) % 23 {
                        0 => -0.,
                        k => (k as f32 - 11.) * 0.37,
                    })
                    .collect();
                Linear::dense([5, 64], data)
            })
            .collect::<Result<_>>()?,
    )?;
    let mx = IndexedLinear::prepare(
        (0..3)
            .map(|e| {
                let codes = (0..5 * 32).map(|i| hash(i, e + 7) as u8).collect();
                let scales = (0..10).map(|i| 120 + (hash(i, e + 3) % 15) as u8).collect();
                MxFp4::from_parts([5, 64], codes, scales).map(Linear::from)
            })
            .collect::<Result<_>>()?,
    )?;
    let shared = RowInput::matrix(1..=3, 64)?;
    let routed = RowInput::matrix(1..=3, 128)?;
    let j = RowInput::matrix(1..=3, 2)?;
    let f = RowInput::matrix(1..=3, 3)?;
    let mut x = device.reserve_io(384)?;
    x.fill(384, |i| (hash(i, 99) % 41) as f32 * 0.25 - 5.)?;
    let mut row = device.reserve_io(192)?;
    row.fill(192, |i| (hash(i, 98) % 41) as f32 * 0.25 - 5.)?;
    let mut scores = device.reserve_io(9)?;
    scores.fill(9, |i| [0.5f32, -1., 2.][(i + i / 3) % 3])?;
    let mut good = device.reserve_io(6)?;
    good.fill(6, |i| [2u32, 0, 1, 1, 0, 2][i])?;
    let mut bad = device.reserve_io(6)?;
    bad.fill(6, |i| [2u32, 0, 1, 3, 0, 2][i])?;
    for (name, bank) in [("dense", &dense), ("mx", &mx)] {
        for ids in [&good, &bad] {
            for (slot, input, routes) in [(&shared, &row, false), (&routed, &x, true)] {
                let mut runs = Vec::new();
                for stock in [true, false] {
                    STOCK_COPY.set(stock);
                    let mut ws = device.workspace()?;
                    let plan = RowProgram::new(slot)
                        .and_then(|p| p.indexed_project(bank, &j)?.prepare(&mut ws, usize::MAX));
                    STOCK_COPY.set(false);
                    let plan = plan?;
                    let mut y = device.reserve_io::<f32>(30)?;
                    let run = plan.run_bound_into(
                        &mut ws,
                        [slot.bind_arg(input), j.bind_arg(ids)],
                        &mut y,
                    );
                    runs.push(run.and_then(|()| {
                        Ok(y.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                    }));
                }
                assert_eq!(runs[0], runs[1], "{name} routed {routes}");
            }
        }
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let plan = RowProgram::new(&shared).and_then(|p| {
                let order = RowProgram::new(&f)?.argsort(true);
                p.indexed_project(bank, &order)?
                    .prepare(&mut ws, usize::MAX)
            });
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut y = device.reserve_io::<f32>(45)?;
            plan.run_bound_into(
                &mut ws,
                [shared.bind_arg(&row), f.bind_arg(&scores)],
                &mut y,
            )?;
            runs.push(y.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(runs[0], runs[1], "{name} proven");
    }
    Ok(())
}

// The one-row fused SiLU-times-up and the 512-row gate_up_prefill against the stock kernels, on 1536-to-8960
// BF16 gate and up projections whose outputs span the exp tail below -80, the plain sigmoid and large
// positives. Only TENSIL_METAL_ROUTE=m1max prepares gate_up_prefill on a GPU that is not an M1 Max.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_gate_up_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    const H: usize = 1536;
    const M: usize = 8960;
    let device = Device::Metal;
    let weights = |seed: u32| {
        let data = (0..M * H)
            .map(|i| {
                let h = (i as u32 ^ seed).wrapping_mul(0x9e37_79b1);
                (0x3c00 + ((h >> 20) % 0x400) as u16) | (h & 0x8000) as u16
            })
            .collect();
        Linear::dense_bf16([M, H], data)
    };
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let prefill =
        std::env::var("TENSIL_METAL_ROUTE").is_ok_and(|r| r.split('+').any(|p| p == "m1max"));
    let (gw, uw) = (weights(1)?, weights(2)?);
    for (rows, max) in [(1, 4), (512, 512)] {
        let slot = Input::new((Dim::dynamic(1..=max)?, H))?;
        let x = Tensor::input(&slot);
        let product = (&x.project(&gw)?.silu() * &x.project(&uw)?)?;
        let mut xb = slot.reserve(device)?;
        xb.fill([rows, H], |i| ((i % H) * 37 % 61 + i / H % 7) as f32 - 30.)?;
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&product);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut yb = y.reserve(device)?;
            device.bf16_route(true);
            plan.run(&mut ws, [slot.bind(&xb)], [y.bind(&mut yb)])?;
            let route = device.bf16_route(true).unwrap();
            let want = usize::from(rows == 512 && prefill);
            assert!(
                route.contains(&format!("\"gate_up_prefill\":{want}")),
                "{rows} rows: {route}"
            );
            runs.push(yb.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        let tail = runs[0]
            .iter()
            .filter(|&&v| f32::from_bits(v).abs() < 1e-20)
            .count();
        assert!(
            tail > 100 && tail < rows * M - 100,
            "{rows} rows: {tail} outputs in the exp tail"
        );
        assert_eq!(runs[0], runs[1], "{rows} rows");
    }
    Ok(())
}

// project_tile against the stock kernel: FP32, BF16 and MXFP4 weights through the graph path, at row tails
// either side of a 32-row tile, and a gpt-oss expert whose MXFP4 down projection splits
// K three ways. The m1 route gives MXFP4 its grouped loads and m5max its 16- and 32-column tiles.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_tile_matches_the_stock_kernel() -> Result<()> {
    use crate::{storage::Projection, Device, Linear, MxFp4};
    let device = Device::Metal;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let value = |i: usize, seed: usize| (hash(i, seed) % 4093) as f32 / 1024. - 2.;
    let mx = |[o, i]: [usize; 2], seed: usize| {
        let codes = (0..o * i / 2).map(|j| hash(j, seed) as u8).collect();
        let scales = (0..o * i / 32)
            .map(|j| 120 + (hash(j, seed + 1) % 15) as u8)
            .collect();
        MxFp4::from_parts([o, i], codes, scales).map(Linear::from)
    };
    let layers = [
        (
            "fp32",
            Linear::dense([192, 128], (0..192 * 128).map(|i| value(i, 1)).collect())?,
        ),
        (
            "bf16",
            Linear::dense_bf16(
                [192, 128],
                (0..192 * 128)
                    .map(|i| (value(i, 2).to_bits() >> 16) as u16)
                    .collect(),
            )?,
        ),
        ("mx", mx([64, 64], 3)?),
        ("mx wide", mx([128, 768], 4)?),
        ("mx wider", mx([832, 768], 5)?),
    ];
    for (name, layer) in &layers {
        let k = layer.widths().0;
        for n in [5, 33, 100] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let p = Projection::new(device, layer, 128, k);
                STOCK_COPY.set(false);
                let mut p = p?;
                let y = p.run(n, if stock { 0xa5 } else { 0x5a }, |i, j| value(j, i + 7))?;
                runs.push(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(runs[0], runs[1], "{name}, {n} rows");
        }
    }
    let (up, down) = (mx([1664, 768], 6)?, mx([768, 832], 7)?);
    let b1: Vec<f32> = (0..1664).map(|i| value(i, 8) / 4.).collect();
    let b2: Vec<f32> = (0..768).map(|i| value(i, 9) / 4.).collect();
    let x = up.input(1..=128);
    let mut input = device.buffer_for(&x)?;
    for n in [5, 33, 100] {
        let mut runs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let block = device.prepare_gpt_oss_expert(&up.forward(&x), &b1, &down, &b2);
            STOCK_COPY.set(false);
            let mut block = block?;
            let mut out = block.output_buffer()?;
            let xs = input.fill_rows(..n, |i, row| {
                row.iter_mut()
                    .enumerate()
                    .for_each(|(j, v)| *v = value(j, i + 11))
            })?;
            let rows = block.run_into(x.bind(&xs), &mut out)?;
            runs.push(
                rows.as_flat()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(runs[0], runs[1], "expert, {n} rows");
    }
    Ok(())
}

// The fallback projections against the stock kernels: FP32 and BF16 weights at widths and depths no tile
// takes, MXFP4 at a width the tile skips and below its four rows on the one- and four-column vector
// kernels, a one-row BF16 down projection from 4096 inputs (project_dense_vec), NVFP4, and 2- to 8-bit integers
// over an odd depth, whose codes cross bytes and whose 4-bit rows end on a lone code in a last group of
// fewer than 32 outputs, through the graph path. Inputs and FP32 weights are thirds, so
// products round and a fused multiply-add shows.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_projection_matches_the_stock_kernels() -> Result<()> {
    use crate::{storage::Projection, Device, Linear, MxFp4, NvFp4, PackedInt};
    let device = Device::Metal;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let value = |i: usize, seed: usize| (hash(i, seed) % 4093) as f32 / 1024. - 2.;
    let codes = |n: usize, seed: usize| (0..n).map(|j| hash(j, seed) as u8).collect::<Vec<_>>();
    let mut layers = vec![
        (
            "fp32".to_string(),
            Linear::dense([70, 100], (0..7000).map(|i| value(i, 1) / 3.).collect())?,
        ),
        (
            "bf16".to_string(),
            Linear::dense_bf16(
                [70, 100],
                (0..7000)
                    .map(|i| (value(i, 2).to_bits() >> 16) as u16)
                    .collect(),
            )?,
        ),
        (
            "mx".to_string(),
            MxFp4::from_parts(
                [70, 256],
                codes(70 * 128, 3),
                (0..70 * 8).map(|j| 120 + (hash(j, 4) % 15) as u8).collect(),
            )
            .map(Linear::from)?,
        ),
        (
            "nv".to_string(),
            NvFp4::from_parts(
                [70, 64],
                codes(70 * 32, 5),
                (0..70 * 4).map(|j| (hash(j, 6) % 0x7f) as u8).collect(),
                0.75,
            )
            .map(Linear::from)?,
        ),
    ];
    layers.push((
        "mx wide".to_string(),
        MxFp4::from_parts(
            [2048, 2048],
            codes(2048 * 1024, 8),
            (0..2048 * 64)
                .map(|j| 120 + (hash(j, 9) % 15) as u8)
                .collect(),
        )
        .map(Linear::from)?,
    ));
    layers.push((
        "bf16 down".to_string(),
        Linear::dense_bf16(
            [64, 4096],
            (0..64 * 4096)
                .map(|i| (value(i, 10).to_bits() >> 16) as u16)
                .collect(),
        )?,
    ));
    for bits in 2..=8u8 {
        let values = (0..7070)
            .map(|i| value(i, 7 + bits as usize))
            .collect::<Vec<_>>();
        let layer = PackedInt::quantize([70, 101], bits, &values).map(Linear::from)?;
        layers.push((format!("int{bits}"), layer));
    }
    for (name, layer) in &layers {
        let k = layer.widths().0;
        for n in [1, 3, 5, 33] {
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let p = Projection::new(device, layer, 64, k);
                STOCK_COPY.set(false);
                let mut p = p?;
                let y = p.run(n, if stock { 0xa5 } else { 0x5a }, |i, j| {
                    value(j, i + 7) / 3.
                })?;
                runs.push(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(runs[0], runs[1], "{name}, {n} rows");
        }
    }
    Ok(())
}

// expand against the stock kernel, which only the M5 Max route builds, and only with Metal 4: BF16 projections that take the expansion kernel
// at 32, 64 and 512 rows, from 256 to 1024 outputs and either way between 1536 and 8960. Inputs are thirds
// so products round, with rows of +0, of -0, and with an Inf and a NaN.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_expansion_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    // TENSIL_M5_PREFILL_GEMM=fp16x2 sends the 1536 and 8960 shapes to its own kernels.
    let m5 = std::env::var("TENSIL_METAL_ROUTE").is_ok_and(|r| r.split('+').any(|p| p == "m5max"))
        && std::env::var_os("TENSIL_M5_PREFILL_GEMM").is_none();
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    for (k, n) in [(256, 1024), (1536, 8960), (8960, 1536)] {
        let bits = (0..n * k)
            .map(|i| ((sample(i, k) / 16.).to_bits() >> 16) as u16)
            .collect();
        let layer = Linear::dense_bf16([n, k], bits)?;
        let x = Input::new((Dim::dynamic(1..=512)?, k))?;
        let mut xb = x.reserve(device)?;
        let mut outs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).project(&layer)?);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let mut yb = y.reserve(device)?;
            let mut out = Vec::new();
            for rows in [32usize, 64, 512] {
                xb.fill([rows, k], |i| {
                    let (r, c) = (i / k, i % k);
                    match r % 8 {
                        1 => 0.,
                        2 => -0.,
                        3 if c == 5 => f32::INFINITY,
                        4 if c == k - 1 => f32::NAN,
                        _ => sample(i, 7) / 3.,
                    }
                })?;
                device.bf16_route(true);
                plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let route = device.bf16_route(true).unwrap();
                let expanded = runs(&route, "expansion");
                if k != 256 && m5 && route.contains("\"metal4\":true") {
                    assert_eq!(expanded, 1, "{k} to {n}, {rows} rows: {route}");
                }
                out.push(expanded as u32);
                out.extend(yb.read()?.iter().map(|v| v.to_bits()));
            }
            outs.push(out);
        }
        let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
        let got = at.map(|i| (i, f32::from_bits(outs[0][i]), f32::from_bits(outs[1][i])));
        assert_eq!(
            got, None,
            "{k} to {n}: (first output that differs, stock, generated)"
        );
    }
    Ok(())
}

// strict_swiglu and strict_swiglu_copy against the stock kernels on the M5 Max route: the 512-row
// 1536-to-8960 SwiGLU MLP with its down projection forwarded, the SwiGLU product as the plan's output, and
// a scratch x whose slot the product, read twice so not forwarded, takes: staged elsewhere and copied back.
// Inputs are thirds so products round, with rows of +0, -0, an Inf, a NaN and 2^100, whose gate overflows.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_strict_swiglu_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let m5 = std::env::var("TENSIL_METAL_ROUTE").is_ok_and(|r| r.split('+').any(|p| p == "m5max"))
        && std::env::var_os("TENSIL_M5_PREFILL_GEMM").is_none()
        && std::env::var_os("TENSIL_M5_P512_SWIGLU").is_none_or(|v| v != "1");
    let weights = |n: usize, k: usize, salt: usize| {
        let bits = (0..n * k)
            .map(|i| ((sample(i, salt) / 64.).to_bits() >> 16) as u16)
            .collect();
        Linear::dense_bf16([n, k], bits)
    };
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut xb = x.reserve(device)?;
    xb.fill([512, 1536], |i| {
        let (r, c) = (i / 1536, i % 1536);
        match r % 16 {
            1 => 0.,
            2 => -0.,
            3 if c == 5 => f32::INFINITY,
            4 if c == 1535 => f32::NAN,
            5 => sample(i, 7) * 2f32.powi(100),
            _ => sample(i, 7) / 3.,
        }
    })?;
    let (gate, up, down) = (
        weights(8960, 1536, 1)?,
        weights(8960, 1536, 2)?,
        weights(1536, 8960, 3)?,
    );
    let mut outs = Vec::new();
    for stock in [true, false] {
        STOCK_COPY.set(stock);
        let mut ws = device.workspace()?;
        let xt = Tensor::input(&x);
        let product = (&xt.project(&gate)?.silu() * &xt.project(&up)?)?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&product.project(&down)?);
        let mlp = outputs.prepare(&mut ws);
        let mut outputs = Outputs::new();
        let z = outputs.request(&product);
        let swiglu = outputs.prepare(&mut ws);
        // x doubled is a scratch row that dies at the projections, so the product can take its slot.
        let doubled = &xt * 2.;
        let reused_product = (&doubled.project(&gate)?.silu() * &doubled.project(&up)?)?;
        let mut outputs = Outputs::new();
        let v = outputs.request(&reused_product.project(&down)?);
        let u = outputs.request(&(&reused_product * 3.));
        let reused = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let (mlp, swiglu, reused) = (mlp?, swiglu?, reused?);
        let (mut yb, mut zb) = (y.reserve(device)?, z.reserve(device)?);
        let mut out = Vec::new();
        device.bf16_route(true);
        mlp.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        out.extend(yb.read()?.iter().map(|v| v.to_bits()));
        swiglu.run(&mut ws, [x.bind(&xb)], [z.bind(&mut zb)])?;
        out.extend(zb.read()?.iter().map(|v| v.to_bits()));
        let (mut vb, mut ub) = (v.reserve(device)?, u.reserve(device)?);
        reused.run(&mut ws, [x.bind(&xb)], [v.bind(&mut vb), u.bind(&mut ub)])?;
        out.extend(vb.read()?.iter().map(|v| v.to_bits()));
        out.extend(ub.read()?.iter().map(|v| v.to_bits()));
        let route = device.bf16_route(true).unwrap();
        let ran = runs(&route, "strict_swiglu");
        if m5 && route.contains("\"metal4\":true") {
            assert_eq!(ran, 3, "{route}");
        }
        out.push(ran as u32);
        outs.push(out);
    }
    let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
    let got = at.map(|i| (i, f32::from_bits(outs[0][i]), f32::from_bits(outs[1][i])));
    assert_eq!(got, None, "(first output that differs, stock, generated)");
    Ok(())
}

// The P512 limb kernels against the stock ones under TENSIL_M5_P512_SWIGLU=1 on the M5 Max route: the
// 512-row 1536-to-8960 SwiGLU of thirds, rows of +0 and -0 included, then of the same x with one element
// whose exponent field is 31, which the decomposition flags, so the native fallback runs instead, then of
// the first x again, which must reset the flag. Stock, generated, stock, then generated prepared as ineligible
// share one workspace, and each run must dispatch its own plan's set: generated only where it was eligible at
// prepare.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_limbs_match_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let switched = std::env::var("TENSIL_METAL_ROUTE")
        .is_ok_and(|r| r.split('+').any(|p| p == "m5max"))
        && std::env::var_os("TENSIL_M5_P512_SWIGLU").is_some_and(|v| v == "1");
    let limbs = switched && unsafe { tensil_metal_mlp_stock() };
    let weights = |n: usize, k: usize, salt: usize| {
        let bits = (0..n * k)
            .map(|i| ((sample(i, salt) / 64.).to_bits() >> 16) as u16)
            .collect();
        Linear::dense_bf16([n, k], bits)
    };
    let (gate, up) = (weights(8960, 1536, 1)?, weights(8960, 1536, 2)?);
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut xb = x.reserve(device)?;
    let mut outs = Vec::new();
    let mut ws = device.workspace()?;
    let allowed = unsafe { tensil_metal_generated_mpp_allowed() };
    for (stock, ineligible) in [(true, false), (false, false), (true, false), (false, true)] {
        STOCK_COPY.set(stock);
        MPP_INELIGIBLE.set(ineligible);
        let xt = Tensor::input(&x);
        let mut outputs = Outputs::new();
        let y = outputs.request(&(&xt.project(&gate)?.silu() * &xt.project(&up)?)?);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        MPP_INELIGIBLE.set(false);
        if switched && tensil_metal_mlp_missing() {
            assert!(
                matches!(plan, Err(Error::Unsupported(_))),
                "the MLP prepared without its limbs"
            );
            return Ok(());
        }
        let plan = plan?;
        let mut yb = y.reserve(device)?;
        let mut out = Vec::new();
        for tiny in [false, true, false] {
            xb.fill([512, 1536], |i| match (i / 1536) % 16 {
                _ if tiny && i == 300 * 1536 + 1000 => f32::from_bits(31 << 23 | 0x2aaaab),
                1 => 0.,
                2 => -0.,
                _ => sample(i, 7) / 3.,
            })?;
            device.bf16_route(true);
            plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
            let route = device.bf16_route(true).unwrap();
            let ran = runs(&route, "p512_swiglu_limbs");
            let generated = runs(&route, "p512_limbs_generated_dispatches");
            if limbs {
                assert_eq!(ran, 1, "{route}");
            }
            if ran != 0 {
                let eligible = !stock && !ineligible && allowed;
                assert_eq!(generated, usize::from(eligible), "{route}");
            }
            out.push(ran as u32);
            out.extend(yb.read()?.iter().map(|v| v.to_bits()));
        }
        outs.push(out);
    }
    assert!(outs[2] == outs[0], "stock after generated on one workspace");
    assert!(outs[3] == outs[0], "generated prepared as ineligible");
    let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
    let got = at.map(|i| (i, f32::from_bits(outs[0][i]), f32::from_bits(outs[1][i])));
    assert_eq!(got, None, "(first output that differs, stock, generated)");
    Ok(())
}

// The generated MPP hooks on the strict SwiGLU and P512 limb routes. Where generated MPP is ineligible, by
// the OS floor or a test's override, preparation lowers no MPP kernel even with lowering forced to fail, and
// the plan gives the stock plan's bits. Where it is eligible, the plan lowers at prepare, a later workspace
// reservation lowers nothing, and a forced lowering failure is the error preparation returns.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_mpp_failures_stop_preparation() -> Result<()> {
    use crate::{Device, Dim, Error, Input, Linear, Outputs, Tensor, Workspace};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let m5 = std::env::var("TENSIL_METAL_ROUTE").is_ok_and(|r| r.split('+').any(|p| p == "m5max"));
    let p512 = std::env::var_os("TENSIL_M5_P512_SWIGLU").is_some_and(|v| v == "1");
    let strict = m5 && !p512 && unsafe { !tensil_metal_strict_swiglu().is_null() };
    let limbs = m5 && p512 && unsafe { tensil_metal_mlp_stock() };
    let allowed = unsafe { tensil_metal_generated_mpp_allowed() };
    let eligible = (strict || limbs) && allowed;
    let weights = |salt: u16| {
        Linear::dense_bf16(
            [8960, 1536],
            (0..8960 * 1536)
                .map(|i| 0x3c00 | ((i as u16 ^ salt) & 0xff))
                .collect(),
        )
    };
    let (gate, up) = (weights(1)?, weights(2)?);
    let x = Input::new((Dim::dynamic(1..=512)?, 1536))?;
    let mut xb = x.reserve(device)?;
    xb.fill([512, 1536], |i| (i % 7) as f32 / 3. - 1.)?;
    let xt = Tensor::input(&x);
    let product = (&xt.project(&gate)?.silu() * &xt.project(&up)?)?;
    let prepare = |ws: &mut Workspace| {
        let mut outputs = Outputs::new();
        let y = outputs.request(&product);
        let before = mpp::LOWERED.get();
        let plan = outputs.prepare(ws).map(|plan| (plan, y));
        (plan, mpp::LOWERED.get() - before)
    };
    let mut yb = Input::new((Dim::dynamic(1..=512)?, 8960))?.reserve(device)?;
    let mut run = |(plan, y): &(crate::rows::PreparedRows, crate::rows::RowOutput<2>),
                   ws: &mut Workspace|
     -> Result<Vec<u32>> {
        plan.run(ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
        Ok(yb.read()?.iter().map(|v| v.to_bits()).collect())
    };
    let mut ws = device.workspace()?;
    STOCK_COPY.set(true);
    let (stock, _) = prepare(&mut ws);
    STOCK_COPY.set(false);
    let want = run(&stock?, &mut ws)?;

    for ineligible in [true, false] {
        MPP_INELIGIBLE.set(ineligible);
        mpp::FAIL_LOWERING.set(true);
        let (plan, lowered) = prepare(&mut ws);
        MPP_INELIGIBLE.set(false);
        mpp::FAIL_LOWERING.set(false);
        if !ineligible && eligible {
            assert_eq!(
                plan.err(),
                Some(Error::Device("forced Metal MPP lowering failure"))
            );
            continue;
        }
        // Other routes may lower other MPP kernels, such as the fp16x2 set, unless the floor excludes them.
        if ineligible || !allowed {
            assert_eq!(lowered, 0, "ineligible {ineligible}");
        }
        assert!(run(&plan?, &mut ws)? == want, "ineligible {ineligible}");
    }

    let (plan, lowered) = prepare(&mut ws);
    let plan = plan?;
    assert!(if allowed {
        lowered > 0 || !eligible
    } else {
        lowered == 0
    });
    assert!(run(&plan, &mut ws)? == want);
    let mut other = device.workspace()?;
    mpp::FAIL_LOWERING.set(true);
    let before = mpp::LOWERED.get();
    let reserved = plan.0.reserve_workspace(&mut other);
    mpp::FAIL_LOWERING.set(false);
    reserved?;
    assert_eq!(mpp::LOWERED.get(), before);
    assert!(run(&plan, &mut other)? == want);
    Ok(())
}

#[cfg(test)]
#[test]
fn decode_gemv_failure_stops_prepare() -> Result<()> {
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    const CHILD: &str = "TENSIL_TEST_GEMV_SLOT";
    let Ok(slot) = std::env::var(CHILD) else {
        // Metal caches each pipeline, including a failed build, for the process.
        for (route, mode, slot) in [
            ("m1max", None, 5),
            ("m5max", None, 5),
            ("m1+capability", None, 5),
            ("m1max", None, 6),
            ("m1", Some("wide4"), 7),
            ("m1+capability", Some("wide4"), 8),
            #[cfg(tensil_cubecl)]
            ("m1max", None, 15),
            #[cfg(tensil_cubecl)]
            ("m1max", None, 16),
            #[cfg(tensil_cubecl)]
            ("m1", Some("wide4"), 17),
            #[cfg(tensil_cubecl)]
            ("m1+capability", Some("wide4"), 18),
            ("m1", None, 5),
            ("m1", Some("tile"), 5),
            ("m1max", Some("tile"), 5),
            ("m1max", None, 0),
            ("m1", Some("wide4"), 0),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["metal::decode_gemv_failure_stops_prepare", "--exact"])
                .env(CHILD, slot.to_string())
                .env("TENSIL_METAL_ROUTE", route)
                .env_remove("TENSIL_DECODE_GEMV")
                .env_remove("TENSIL_METAL_FUSE_RESIDUAL")
                .env_remove("TENSIL_DECODE_FUSE_QKV");
            if let Some(mode) = mode {
                child.env("TENSIL_DECODE_GEMV", mode);
            }
            if slot == 6 || slot == 16 {
                child.env("TENSIL_METAL_FUSE_RESIDUAL", "1");
            }
            if slot == 8 || slot == 18 {
                child.env("TENSIL_DECODE_FUSE_QKV", "1");
            }
            let out = child.output().unwrap();
            let log = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && log.contains("1 passed"),
                "{route} {mode:?} slot {slot}: {log}{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return Ok(());
    };
    let slot = slot.parse::<u32>().unwrap();
    let mode = std::env::var("TENSIL_DECODE_GEMV").unwrap_or_default();
    let off_gate = std::env::var("TENSIL_METAL_ROUTE").unwrap() == "m1";
    let eligible = mode == "wide4" || (mode != "tile" && !off_gate);
    if mode == "tile" {
        let down = Linear::dense_bf16([1536, 8960], vec![0x3f80; 1536 * 8960])?;
        let plan = Plan::raw_stage(&down, &(1..=1), true, false)?;
        assert_eq!(
            unsafe { tensil_metal_runs_single_down(plan.handle.as_ptr()) },
            off_gate
        );
    }
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    for (rows, width) in [(2, 256), (1, 320), (1, 256)] {
        let x = Input::new((Dim::dynamic(rows..=32)?, 1536))?;
        let layer = Linear::dense_bf16([width, 1536], vec![0x3f80; width * 1536])?;
        let decode = eligible && rows == 1 && width == 256;
        for miss in [slot, 0] {
            let mut outputs = Outputs::new();
            let y = outputs.request(&Tensor::input(&x).project(&layer)?);
            device.bf16_route(true);
            GEMV_MISS.set(miss);
            let plan = outputs.prepare(&mut ws);
            GEMV_MISS.set(0);
            let failed = decode && slot != 0;
            if failed {
                assert!(
                    matches!(plan, Err(Error::Device(s)) if s.contains("TENSIL_DECODE_GEMV=tile"))
                );
            } else {
                let mut xb = x.reserve(device)?;
                xb.fill([rows, 1536], |_| 1.)?;
                let mut yb = y.reserve(device)?;
                plan?.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                assert!(yb.read()?.iter().all(|&v| v == 1536.));
            }
            let route = device.bf16_route(true).unwrap();
            for (name, expected) in [
                ("decode_gemv_prepare_failures", failed),
                (
                    "decode_gemv_dispatches",
                    decode && !failed && mode != "wide4",
                ),
                (
                    "decode_wide4_dispatches",
                    decode && !failed && mode == "wide4",
                ),
                ("decode_mma_dispatches", false),
            ] {
                assert!(
                    route.contains(&format!("\"{name}\":{},", usize::from(expected))),
                    "{route}"
                );
            }
            assert!(
                route.contains(&format!("\"decode_gemv_tile\":{}", mode == "tile")),
                "{route}"
            );
        }
    }
    Ok(())
}

// The decode GEMVs against the stock kernels: one-row BF16 projections at every width they serve, alone
// and followed by a residual add, under the TENSIL_DECODE_GEMV and TENSIL_METAL_FUSE_RESIDUAL the process
// started with. The wide4 opt-in also enables GEMV on other Apple7 routes.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_decode_gemv_matches_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    for (k, n) in [(1536, 256), (1536, 1536), (1536, 8960), (8960, 1536)] {
        let bits = (0..n * k)
            .map(|i| ((sample(i, k) / 16.).to_bits() >> 16) as u16)
            .collect();
        let layer = Linear::dense_bf16([n, k], bits)?;
        let row = Dim::dynamic(1..=1)?;
        let (slot, res) = (Input::new((row, k))?, Input::new((row, n))?);
        let mut xb = slot.reserve(device)?;
        let mut rb = res.reserve(device)?;
        xb.fill([1, k], |i| sample(i, 5) * 3.)?;
        rb.fill([1, n], |i| sample(i, 6) * 2.)?;
        let mut outs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let projected = Tensor::input(&slot).project(&layer)?;
            let y = outputs.request(&projected);
            let z =
                outputs.request(&(&Tensor::input(&slot).project(&layer)? + &Tensor::input(&res))?);
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut yb, mut zb) = (y.reserve(device)?, z.reserve(device)?);
            plan.run(
                &mut ws,
                [slot.bind(&xb), res.bind(&rb)],
                [y.bind(&mut yb), z.bind(&mut zb)],
            )?;
            let mut out = yb.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            out.extend(zb.read()?.iter().map(|v| v.to_bits()));
            outs.push(out);
        }
        let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
        assert_eq!(at, None, "{k} to {n}: first output that differs");
    }
    Ok(())
}

// decode_gemv_qkv against the stock kernel: one decode token's Q, K and V projections with bias, RoPE on
// Q and K, and K and V appended three rows into their caches, under the TENSIL_DECODE_FUSE_QKV the process
// started with. With it and the capability route, K's and V's projections end in the fused kernel, with
// and without rotation.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_fused_qkv_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let rows = Dim::dynamic(1..=8)?;
    let keys = Dim::dynamic(1..=8)?;
    let (x, rot) = (Input::new((rows, 1536))?, Input::new((rows, 1, 64, 2, 2))?);
    let (mut xb, mut rb) = (x.reserve(device)?, rot.reserve(device)?);
    xb.fill([1, 1536], |i| sample(i, 3))?;
    rb.fill([1, 1, 64, 2, 2], |i| {
        let (s, c) = ((i / 4) as f32 * 0.37).sin_cos();
        [c, -s, s, c][i % 4] * (i % 7 != 0) as u8 as f32
    })?;
    let mut outs = Vec::new();
    for stock in [true, false] {
        STOCK_COPY.set(stock);
        let mut ws = device.workspace()?;
        let xt = Tensor::input(&x);
        let rotation = Tensor::input(&rot);
        let project = |salt: usize, width: usize| -> Result<Tensor<2>> {
            let bits = (0..width * 1536)
                .map(|i| ((sample(i, salt) / 16.).to_bits() >> 16) as u16)
                .collect();
            let bias = (0..width).map(|i| sample(i, salt ^ 0x55)).collect();
            let p = xt.project(&Linear::dense_bf16([width, 1536], bits)?)?;
            &p + &Tensor::constant_owned([width], bias)?
        };
        let rope = |sum: Tensor<2>, heads: usize| -> Result<Tensor<2>> {
            let pairs = sum
                .reshape((rows, heads, 2, 64, 1))?
                .permute([0, 1, 3, 2, 4])?;
            rotation
                .matmul(&pairs)?
                .permute([0, 1, 3, 2, 4])?
                .reshape((rows, heads * 128))
        };
        let mut outputs = Outputs::new();
        let q = outputs.request(&rope(project(6, 1536)?, 12)?);
        let (_, k) = rope(project(1, 256)?, 2)?.append_rows(keys, &mut outputs)?;
        let (_, v) = project(2, 256)?.append_rows(keys, &mut outputs)?;
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let (mut qb, mut kb, mut vb) = (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
        kb.fill([3, 256], |i| sample(i, 4))?;
        vb.fill([3, 256], |i| sample(i, 5))?;
        device.bf16_route(true);
        plan.run(
            &mut ws,
            (x.bind(&xb), rot.bind(&rb)),
            [q.bind(&mut qb), k.bind(&mut kb), v.bind(&mut vb)],
        )?;
        let route = device.bf16_route(true).unwrap();
        let mut out = Vec::new();
        for b in [qb.read()?, kb.read()?, vb.read()?] {
            out.extend(b.iter().map(|v| v.to_bits()));
        }
        let fused = runs(&route, "fused_qkv_dispatches");
        if std::env::var_os("TENSIL_DECODE_FUSE_QKV").is_some() && tensil_metal_capability() {
            assert_eq!(fused, 2, "{route}");
            assert_eq!(runs(&route, "post_qkv_dispatches"), 1, "{route}");
        } else if std::env::var_os("TENSIL_DECODE_FUSE_QKV").is_none() {
            assert_eq!(fused, 0, "{route}");
        }
        outs.push((out, fused));
    }
    assert_eq!(outs[0].1, outs[1].1, "fused dispatches differ");
    let at = outs[0].0.iter().zip(&outs[1].0).position(|(a, b)| a != b);
    assert_eq!(at, None, "first output that differs");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires the base M1 route"]
fn gate_p32_tile32_matches_64_columns() -> Result<()> {
    use crate::{storage::Projection, Device, Linear};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.;
    let weights = (0..8960 * 1536)
        .map(|i| (sample(i).to_bits() >> 16) as u16)
        .collect();
    let layer = Linear::dense_bf16([8960, 1536], weights)?;
    let mut plan = Projection::new(device, &layer, 33, 1536)?;
    let mut run = |n, kernel: &str| -> Result<Vec<u32>> {
        device.bf16_route(true);
        let out = plan.run(n, 0xa5, |r, c| sample(1536 * r + c + 71))?;
        let route = device.bf16_route(true).unwrap();
        assert!(route.contains(&format!("\"{kernel}\":1")), "{route}");
        Ok(out[..32 * 8960].iter().map(|x| x.to_bits()).collect())
    };
    let narrow = run(32, "gate_p32_tile32")?;
    let wide = run(33, "project_tile")?;
    assert_eq!(narrow.iter().zip(wide).position(|(&a, b)| a != b), None);
    Ok(())
}

// mlp_k64 and expand16 against the stock kernels on 1536 <-> 8960 BF16 projections at 32 and 512 rows. Only
// TENSIL_METAL_ROUTE=m1max prepares them on a GPU that is not an M1 Max.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_mlp_tiles_match_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let prepared =
        std::env::var("TENSIL_METAL_ROUTE").is_ok_and(|r| r.split('+').any(|p| p == "m1max"));
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    let value = |i: usize, seed: usize| (hash(i, seed) % 4093) as f32 / 1024. - 2.;
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    for (k, n) in [(1536, 8960), (8960, 1536)] {
        let bits = (0..n * k)
            .map(|i| ((value(i, k) / 64.).to_bits() >> 16) as u16)
            .collect();
        let layer = Linear::dense_bf16([n, k], bits)?;
        let slot = Input::new((Dim::dynamic(1..=512)?, k))?;
        let mut xb = slot.reserve(device)?;
        for rows in [32, 512] {
            xb.fill([rows, k], |i| value(i, 5))?;
            let kernel = if rows == 512 && n == 8960 {
                "expand16"
            } else {
                "mlp_k64"
            };
            let mut outs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace()?;
                let mut outputs = Outputs::new();
                let y = outputs.request(&Tensor::input(&slot).project(&layer)?);
                let plan = outputs.prepare(&mut ws);
                STOCK_COPY.set(false);
                let plan = plan?;
                let mut yb = y.reserve(device)?;
                device.bf16_route(true);
                plan.run(&mut ws, [slot.bind(&xb)], [y.bind(&mut yb)])?;
                let route = device.bf16_route(true).unwrap();
                assert_eq!(
                    runs(&route, kernel),
                    usize::from(prepared),
                    "{k} to {n}, {rows} rows: {route}"
                );
                outs.push(yb.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(outs[0], outs[1], "{k} to {n}, {rows} rows");
        }
    }
    Ok(())
}

// prefill8 against the stock kernel: causal chunks appended to K/V caches, so the generated kernel runs at
// every key capacity up to the 513 keys the FP32 schedule fuses, with infinite and NaN values the masked V
// scan must find or skip at every key offset in a group of four. One-row chunks take the decode path,
// and seven of them leave every later row group a seven-key scalar tail. Nine decode steps after 504 keys
// reach 513 keys, odd and even, with and without non-finite values, for the routes that fuse decode.
// Without Apple7 there is no stock prefill8 and it checks nothing.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_prefill_matches_the_stock_kernel() -> Result<()> {
    // attn_f32 takes the 512-row prefill site this test counts.
    if std::env::var_os("TENSIL_FP32_ATTN").is_some() || attn_f32()?.is_some() {
        use std::io::Write;
        std::io::stdout()
            .write_all(b"test metal::generated_prefill_matches_the_stock_kernel: skipped under TENSIL_FP32_ATTN\n")
            .unwrap();
        return Ok(());
    }
    use crate::{Device, Dim, Input, Outputs, Tensor};
    if unsafe { tensil_metal_prefill_pipeline() }.is_null() {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let hash = |i: usize, seed: usize| ((i * 2654435761 + seed * 40503) >> 7) as u32;
    // Full 24-bit mantissas, so a sum in another order rounds differently.
    let value = |i: usize, seed: usize| {
        let h = hash(i, seed).wrapping_mul(0x9e37_79b1) ^ hash(i + 1, seed);
        (h >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let rows = Dim::dynamic(1..=512)?;
    let keys = Dim::dynamic(1..=513)?;
    let (q, k, v) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, 256))?,
    );
    let steps = [504, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    for (chunks, poison) in [
        (&[8usize, 136, 200, 16][..], true),
        (&[1, 512], true),
        (&[504, 8], true),
        (&[1, 1, 1, 1, 1, 1, 1, 128, 64, 304], true),
        (&steps, true),
        (&steps, false),
    ] {
        let mut outs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
            let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
            let qt = (&Tensor::input(&q) * 1.)
                .reshape((rows, 2, 6, 128))?
                .permute([1, 2, 0, 3])?;
            let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
            let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
            let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
            let y = outputs.request(
                &p.matmul(&vt)?
                    .permute([2, 0, 1, 3])?
                    .reshape((rows, 1536))?,
            );
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut qb, mut kb, mut vb) =
                (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
            let (mut kcb, mut vcb, mut yb) =
                (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
            let mut out = Vec::new();
            let mut cursor = 0;
            for &n in chunks {
                qb.fill([n, 1536], |i| value(cursor * 1536 + i, 1) * 4.)?;
                kb.fill([n, 256], |i| value(cursor * 256 + i, 2))?;
                vb.fill([n, 256], |i| match cursor * 256 + i {
                    j if !poison => value(j, 3),
                    j if j == 297 * 256 + 9 || j == 299 * 256 + 11 => f32::NAN,
                    j if j == 298 * 256 + 10 => f32::INFINITY,
                    j if j == 300 * 256 + 5 => f32::INFINITY,
                    j if j == 340 * 256 + 130 => f32::NAN,
                    j if j == 500 * 256 + 7 => f32::NEG_INFINITY,
                    j => value(j, 3),
                })?;
                device.bf16_route(true);
                plan.run(
                    &mut ws,
                    [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
                    [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut yb)],
                )?;
                let route = device.bf16_route(true).unwrap();
                assert_eq!(
                    runs(&route, "scan1") + runs(&route, "scan4"),
                    usize::from(n % 8 == 0),
                    "{n} rows after {cursor}: {route}"
                );
                out.extend(yb.read()?.iter().map(|v| v.to_bits()));
                cursor += n;
            }
            outs.push(out);
        }
        let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
        assert_eq!(
            at.map(|i| (i / 1536, i % 1536)),
            None,
            "{chunks:?}: first (row, column) that differs"
        );
    }
    Ok(())
}

// The M5 Max V-tag pair against the stock pair: a 512-row chunk whose V is a projection plus bias appended
// to an empty cache, so post_vtags writes V and its tags and prefill8_vtags reads them, with non-finite V
// rows at several keys and none, then a one-row step that takes the untagged decode route. On the M5 Max
// route each plan's own pair must write once and read once; under TENSIL_PREFILL_ATTN=flash the tagged V is
// written but flash_f32 consumes it, and under TENSIL_M5_P512_SWIGLU=1 post_qkv does not run the V append.
// Elsewhere both plans run untagged and only the bits are compared.
#[cfg(test)]
#[test]
fn generated_v_tags_match_the_stock_kernels() -> Result<()> {
    check_v_tags(false, false)
}

#[cfg(test)]
#[test]
#[ignore = "requires the M5 Max route"]
fn v_tags_match_untagged_scan() -> Result<()> {
    check_v_tags(true, false)
}

#[cfg(all(test, not(tensil_cubecl)))]
#[test]
fn smaller_m5_max_keeps_stock_tags() {
    M5_RESIDUAL_ADD.set(Some((true, 32)));
    V_TAGS.set(true);
    let pair = v_tag_pipelines();
    V_TAGS.set(M5_V_TAGS);
    M5_RESIDUAL_ADD.set(None);
    assert_eq!(pair, Ok(None));
}

#[cfg(all(test, not(tensil_cubecl)))]
#[test]
#[ignore = "requires TENSIL_M5_V_TAGS=invalid on the 40-core M5 Max route"]
fn invalid_v_tag_selector_fails_prepare() {
    assert_eq!(
        check_v_tags(false, false),
        Err(Error::Unsupported("TENSIL_M5_V_TAGS: expected stock"))
    );
}

#[cfg(all(test, not(tensil_cubecl)))]
#[test]
#[ignore = "requires a 40-core M5 Max and its own process: fallback counts persist"]
fn failed_tag_writer_keeps_the_stock_pair() -> Result<()> {
    FAIL_SOURCE.set(Some(c"post_vtags"));
    check_tag_fallback()
}

#[cfg(all(test, not(tensil_cubecl)))]
#[test]
#[ignore = "requires a 40-core M5 Max and its own process: fallback counts persist"]
fn failed_tag_reader_keeps_the_stock_pair() -> Result<()> {
    FAIL_SOURCE.set(Some(c"prefill8_vtags"));
    check_tag_fallback()
}

#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
#[test]
#[ignore = "requires its own 40-core M5 Max process: the native pair caches failure"]
fn failed_writer_pipeline_keeps_the_stock_pair() -> Result<()> {
    check_tag_pipeline_failure(1)
}

#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
#[test]
#[ignore = "requires its own 40-core M5 Max process: the native pair caches failure"]
fn failed_reader_pipeline_keeps_the_stock_pair() -> Result<()> {
    check_tag_pipeline_failure(2)
}

#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
#[test]
#[ignore = "requires its own 40-core M5 Max process: the native pair caches failure"]
fn short_writer_pipeline_keeps_the_stock_pair() -> Result<()> {
    check_tag_pipeline_failure(3)
}

#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
fn check_tag_pipeline_failure(stage: u32) -> Result<()> {
    unsafe extern "C" {
        safe fn tensil_metal_test_tag_failure(stage: u32) -> u32;
    }
    assert_eq!(tensil_metal_test_tag_failure(stage), 0);
    check_tag_fallback()?;
    assert_eq!(tensil_metal_test_tag_failure(0), 0);
    Ok(())
}

#[cfg(all(test, not(tensil_cubecl)))]
fn check_tag_fallback() -> Result<()> {
    assert!(m5_40_core());
    check_v_tags(false, true)?;
    assert_eq!(FAIL_SOURCE.get(), None);
    assert!(bf16_route(false).contains(r#""implementation_fallbacks":{"v_tags":1}"#));
    Ok(())
}

#[cfg(test)]
fn check_v_tags(untagged: bool, fallback: bool) -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    #[cfg(tensil_metal_test_hooks)]
    unsafe extern "C" {
        safe fn tensil_metal_test_tag_order() -> u32;
    }
    const IN: usize = 64;
    // The forced M5 Max route is CI's witness for the V-tag pair, so a missing prefill8 fails there; other
    // hosts without one check nothing.
    let forced =
        std::env::var("TENSIL_METAL_ROUTE").is_ok_and(|r| r.split('+').any(|p| p == "m5max"));
    if unsafe { tensil_metal_prefill_pipeline() }.is_null() {
        assert!(
            !forced && !untagged,
            "no prefill8 on the forced M5 Max route"
        );
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let value = |i: usize, seed: usize| {
        let h = ((i * 2654435761 + seed * 40503) >> 7) as u32;
        let h = h.wrapping_mul(0x9e37_79b1) ^ (h >> 13);
        (h >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let simd = cfg!(tensil_cubecl)
        && std::env::var_os("TENSIL_FP32_ATTN").is_some_and(|v| v == "simd")
        && !tensil_metal_prefill_32_only();
    let writes = tensil_metal_m5_max()
        && !simd
        && std::env::var_os("TENSIL_M5_P512_SWIGLU").is_none_or(|v| v != "1");
    let eligible = cfg!(tensil_cubecl)
        || (tensil_metal_gpu_cores() == 40
            && !std::env::var("TENSIL_METAL_ROUTE")
                .is_ok_and(|r| r.split('+').any(|p| p == "capability"))
            && std::env::var_os("TENSIL_M5_V_TAGS").is_none());
    let flash = std::env::var_os("TENSIL_PREFILL_ATTN").is_some();
    let reads = writes && !flash;
    assert!(!(untagged || fallback) || (reads && eligible));
    let rows = Dim::dynamic(1..=513)?;
    let (q, k, x) = (
        Input::new((rows, 1536))?,
        Input::new((rows, 256))?,
        Input::new((rows, IN))?,
    );
    let wv = Linear::dense([256, IN], (0..256 * IN).map(|i| value(i, 4) / 8.).collect())?;
    let bv = (0..256).map(|i| value(i, 5)).collect::<Vec<_>>();
    #[cfg(not(tensil_cubecl))]
    let mut built = V_TAG_PAIR.get().is_some();
    for (chunks, poison) in [
        (&[512usize, 512][..], &[][..]),
        (&[1, 512], &[15, 16, 512]),
        (&[512usize, 1][..], &[297usize, 298, 340, 500, 511][..]),
        (&[512, 1], &[0, 15, 16]),
        (&[512, 1], &[]),
        (&[32], &[]),
        (&[511], &[]),
        (&[513], &[]),
    ] {
        let capacity = chunks.iter().sum::<usize>().max(513);
        let keys = Dim::dynamic(1..=capacity)?;
        let mut outs = Vec::new();
        for stock in [true, false] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
            let v = &Tensor::input(&x).project(&wv)? + &Tensor::constant_owned([256], bv.clone())?;
            let (vc, vo) = v?.append_rows(keys, &mut outputs)?;
            let qt = (&Tensor::input(&q) * 1.)
                .reshape((rows, 2, 6, 128))?
                .permute([1, 2, 0, 3])?;
            let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
            let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
            let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
            let y = outputs.request(
                &p.matmul(&vt)?
                    .permute([2, 0, 1, 3])?
                    .reshape((rows, 1536))?,
            );
            #[cfg(tensil_cubecl)]
            STOCK_COPY.set(stock && !untagged);
            #[cfg(not(tensil_cubecl))]
            V_TAGS.set(!stock || untagged);
            UNTAGGED.set(stock && untagged);
            let plan = outputs.prepare(&mut ws);
            UNTAGGED.set(false);
            #[cfg(tensil_cubecl)]
            STOCK_COPY.set(false);
            #[cfg(not(tensil_cubecl))]
            V_TAGS.set(M5_V_TAGS);
            let plan = plan?;
            #[cfg(not(tensil_cubecl))]
            {
                built |=
                    capacity == 513 && tensil_metal_m5_max() && eligible && (!stock || untagged);
                assert_eq!(
                    V_TAG_PAIR.get().is_some(),
                    built,
                    "{chunks:?} stock={stock}"
                );
                if built {
                    assert_eq!(V_TAG_PAIR.get() == Some(&0), fallback);
                }
            }
            let (mut qb, mut kb, mut xb) =
                (q.reserve(device)?, k.reserve(device)?, x.reserve(device)?);
            let (mut kcb, mut vcb, mut yb) =
                (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
            let mut out = Vec::new();
            let mut cursor = 0;
            for &n in chunks {
                qb.fill([n, 1536], |i| value(cursor * 1536 + i, 1) * 4.)?;
                kb.fill([n, 256], |i| value(cursor * 256 + i, 2))?;
                xb.fill([n, IN], |i| match cursor + i / IN {
                    r if poison.contains(&r) && i % IN == r % IN => f32::INFINITY,
                    _ => value(cursor * IN + i, 3),
                })?;
                device.bf16_route(true);
                #[cfg(tensil_metal_test_hooks)]
                tensil_metal_test_tag_order();
                plan.run(
                    &mut ws,
                    [q.bind(&qb), k.bind(&kb), x.bind(&xb)],
                    [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut yb)],
                )?;
                let route = device.bf16_route(true).unwrap();
                let matched = n == 512 && cursor == 0 && capacity == 513;
                if matched && tensil_metal_m5_max() {
                    assert_eq!(
                        runs(&route, "attn_f32_dispatches"),
                        usize::from(simd),
                        "{route}"
                    );
                    assert_eq!(
                        runs(&route, "flash_f32_dispatches"),
                        usize::from(flash && !simd),
                        "{route}"
                    );
                }
                let site = matched && !(stock && untagged);
                #[cfg(tensil_metal_test_hooks)]
                assert_eq!(
                    tensil_metal_test_tag_order(),
                    if !site || !writes {
                        0
                    } else if reads {
                        12
                    } else {
                        1
                    }
                );
                for (name, on) in [("post_vtags", writes), ("prefill8_vtags", reads)] {
                    let first = usize::from(on && site);
                    let (s, g) = (
                        runs(&route, name),
                        runs(&route, &format!("{name}_generated")),
                    );
                    assert_eq!(
                        (s, g),
                        if stock || !eligible || fallback {
                            (first, 0)
                        } else {
                            (0, first)
                        },
                        "{name}: {route}"
                    );
                }
                out.extend(yb.read()?.iter().map(|v| v.to_bits()));
                out.extend(vcb.read()?.iter().map(|v| v.to_bits()));
                cursor += n;
            }
            outs.push(out);
        }
        let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
        assert_eq!(outs[0].len(), outs[1].len());
        assert_eq!(
            at, None,
            "{chunks:?} {poison:?}: first output word that differs"
        );
    }
    Ok(())
}

// flash_f32, under the TENSIL_PREFILL_ATTN=flash the process started with, and a BF16-input plan's
// flash_bf16 and RMSNorm with gain against the stock kernels, Q normed first: causal chunks appended to
// K/V caches, so query blocks end inside a row group and key steps end inside a 16-key tile, past 513
// keys under BF16 inputs. flash_f32 must give NaN where V is not finite at a key past a block's last
// tile and keep finite rows that cannot see one.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_flash_matches_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor, WorkingPrecision};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let flash_f32 = unsafe { !tensil_metal_flash_f32(std::ptr::null()).is_null() };
    let bf16 = !tensil_metal_bf16_stages().is_null();
    for (precision, kernel, chunks) in [
        (
            WorkingPrecision::F32,
            "flash_f32_dispatches",
            &[40usize, 33, 64, 5, 300][..],
        ),
        (
            WorkingPrecision::Bf16Inputs,
            "flash_bf16_dispatches",
            &[40, 33, 64, 5, 300, 600, 47],
        ),
    ] {
        if !(if precision == WorkingPrecision::F32 {
            flash_f32
        } else {
            bf16
        }) {
            continue;
        }
        let cap = chunks.iter().sum::<usize>();
        let (rows, keys) = (Dim::dynamic(1..=cap)?, Dim::dynamic(1..=cap)?);
        let (q, k, v) = (
            Input::new((rows, 1536))?,
            Input::new((rows, 256))?,
            Input::new((rows, 256))?,
        );
        let mut outs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace_with(precision)?;
            let mut outputs = Outputs::new();
            let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
            let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
            let gain = (0..1536).map(|i| sample(i, 4)).collect::<Vec<_>>();
            let normed =
                (&Tensor::input(&q).rms_norm(1, 1e-6)? * &Tensor::constant_owned([1536], gain)?)?;
            let qt = normed.reshape((rows, 2, 6, 128))?.permute([1, 2, 0, 3])?;
            let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
            let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
            let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
            let y = outputs.request(
                &p.matmul(&vt)?
                    .permute([2, 0, 1, 3])?
                    .reshape((rows, 1536))?,
            );
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            let plan = plan?;
            let (mut qb, mut kb, mut vb) =
                (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
            let (mut kcb, mut vcb, mut yb) =
                (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
            let mut out = Vec::new();
            let mut cursor = 0;
            for &n in chunks {
                qb.fill([n, 1536], |i| sample(cursor * 1536 + i, 1) * 4.)?;
                kb.fill([n, 256], |i| sample(cursor * 256 + i, 2))?;
                vb.fill([n, 256], |i| match cursor * 256 + i {
                    j if j == 100 * 256 + 9 => f32::NAN,
                    j if j == 140 * 256 + 130 => f32::INFINITY,
                    j if j == 400 * 256 + 20 => f32::NAN,
                    j if j == 420 * 256 + 200 => f32::NEG_INFINITY,
                    j => sample(j, 3),
                })?;
                device.bf16_route(true);
                plan.run(
                    &mut ws,
                    [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
                    [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut yb)],
                )?;
                let route = device.bf16_route(true).unwrap();
                assert_eq!(
                    runs(&route, kernel),
                    usize::from(n >= 32),
                    "{precision:?}, {n} rows after {cursor}: {route}"
                );
                out.extend(yb.read()?.iter().map(|v| v.to_bits()));
                cursor += n;
            }
            outs.push(out);
        }
        let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
        assert_eq!(
            at.map(|i| (i / 1536, i % 1536)),
            None,
            "{precision:?}: first (row, column) that differs"
        );
        assert!(outs[0].iter().any(|&b| f32::from_bits(b).is_nan()));
    }
    Ok(())
}

// The gpt-oss expert's activate and add_bias against the stock kernels: gates and linear halves past both
// clamps, and row counts on both sides of the 4..=64 rows where an Apple10 route splits the MXFP4 down
// projection's K in three and add_bias sums the partials.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_expert_steps_match_the_stock_kernels() -> Result<()> {
    use crate::{Device, Linear, MxFp4};
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let hash = |i: usize| (i as u32).wrapping_mul(0x9e3779b1) >> 16;
    let rows = |n: usize, salt: usize| {
        (0..n)
            .map(|r| std::array::from_fn::<f32, 64, _>(|c| sample(r * 64 + c, salt)))
            .collect::<Vec<_>>()
    };
    let up = Linear::from_rows(rows(1536, 1))?;
    let down: Linear = MxFp4::from_parts(
        [128, 768],
        (0..128 * 384).map(|i| (hash(i) >> 8) as u8).collect(),
        (0..128 * 24)
            .map(|i| 118 + (hash(i) >> 4) as u8 % 6)
            .collect(),
    )?
    .into();
    let b1: Vec<_> = (0..1536).map(|i| sample(i, 3) * 4.).collect();
    let b2: Vec<_> = (0..128).map(|i| sample(i, 4)).collect();
    let x = up.input(1..=64);
    let p = up.forward(&x);
    let mut outs = Vec::new();
    for stock in [true, false] {
        STOCK_COPY.set(stock);
        let expert = Device::Metal.prepare_gpt_oss_expert(&p, &b1, &down, &b2);
        STOCK_COPY.set(false);
        let mut expert = expert?;
        let mut input = Device::Metal.buffer_for(&x)?;
        let mut output = expert.output_buffer()?;
        let mut out = Vec::new();
        for n in [1usize, 3, 4, 33, 64] {
            let active = input.fill_rows(..n, |i, r| {
                r.iter_mut()
                    .enumerate()
                    .for_each(|(c, v)| *v = sample((n * 64 + i) * 64 + c, 5) * 3.)
            })?;
            let y = expert.run_into(x.bind(&active), &mut output)?;
            out.extend(y.as_flat().iter().map(|v| v.to_bits()));
        }
        outs.push(out);
    }
    let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
    assert_eq!(at, None, "first output that differs");
    Ok(())
}

// fp16x2_split against the stock kernel, under the TENSIL_M5_PREFILL_GEMM=fp16x2 and M5 Max route the
// process started with; without the fp16x2 pipelines, whose sites then fail to prepare, it checks nothing.
// MLP and down projections at 32 and
// 512 rows whose row scales span 2^-120 to 2^100 and a row whose small elements sit 2^30 under its peak,
// so planes go subnormal, with a zero row and a row just under the 0x1.ffep127 limit; then calls with an
// element at the limit, in the threadgroup's seventh simdgroup, or a NaN, the last in row 500, which only
// the GEMMs' last simdgroup and the final 32 rows see, which send the call to the default kernels. The 2^100 rows overflow the MLP's hidden values, so its down call falls back too.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_fp16x2_split_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    if tensil_metal_fp16x2_bytes() == 0 || tensil_metal_fp16x2_failed() {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let runs = |route: &str, name: &str| {
        let key = format!("\"{name}\":");
        let at = route.find(&key).expect(name) + key.len();
        let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        route[at..at + digits].parse::<usize>().unwrap()
    };
    let weights = |n: usize, k: usize, salt: usize| {
        let bits = (0..n * k)
            .map(|i| ((sample(i, salt) / 64.).to_bits() >> 16) as u16)
            .collect();
        Linear::dense_bf16([n, k], bits)
    };
    let input = |i: usize, width: usize, bad: u32| {
        let (row, col) = (i / width, i % width);
        let v = sample(i, 9) + sample(i, 10) / 4096.;
        match row % 16 {
            _ if bad == 1 && i == 5 * width + 200 => f32::from_bits(0x7f7ff000),
            _ if bad == 2 && i == 9 * width + 1 => f32::NAN,
            _ if bad == 3 && i == 500 * width + 3 => f32::NAN,
            8 if col == 0 => 3.,
            8 => v * 2f32.powi(-30),
            2 if col == 7 => f32::from_bits(0x7f7fefff),
            3 => 0.,
            4 => v * 2f32.powi(-120),
            6 => v * 2f32.powi(100),
            7 => v * 2f32.powi(-140),
            _ => v,
        }
    };
    let rows = Dim::dynamic(1..=512)?;
    let (x, a) = (Input::new((rows, 1536))?, Input::new((rows, 8960))?);
    let (mut xb, mut ab) = (x.reserve(device)?, a.reserve(device)?);
    let mut outs = Vec::new();
    for stock in [true, false] {
        STOCK_COPY.set(stock);
        let mut ws = device.workspace()?;
        let xt = Tensor::input(&x);
        let gate = xt.project(&weights(8960, 1536, 1)?)?;
        let up = xt.project(&weights(8960, 1536, 2)?)?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&(&gate.silu() * &up)?.project(&weights(1536, 8960, 3)?)?);
        let mlp = outputs.prepare(&mut ws);
        let mut outputs = Outputs::new();
        let z = outputs.request(&Tensor::input(&a).project(&weights(1536, 8960, 5)?)?);
        let down = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let (mlp, down) = (mlp?, down?);
        let (mut yb, mut zb) = (y.reserve(device)?, z.reserve(device)?);
        let mut out = Vec::new();
        for n in [32usize, 512] {
            for bad in [0u32, 1, 2, 3] {
                if bad == 3 && n < 512 {
                    continue;
                }
                xb.fill([n, 1536], |i| input(i, 1536, bad))?;
                ab.fill([n, 8960], |i| input(i, 8960, bad))?;
                device.bf16_route(true);
                mlp.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                out.extend(yb.read()?.iter().map(|v| v.to_bits()));
                down.run(&mut ws, [a.bind(&ab)], [z.bind(&mut zb)])?;
                out.extend(zb.read()?.iter().map(|v| v.to_bits()));
                let route = device.bf16_route(true).unwrap();
                let ran = ["fp16x2_swiglu", "fp16x2_down", "fp16x2_fallbacks"]
                    .map(|name| runs(&route, name));
                assert_eq!(ran[..2], [1, 2], "{n} rows, bad {bad}: {route}");
                assert!(bad == 0 || ran[2] >= 2, "{n} rows, bad {bad}: {route}");
                out.push(ran[2] as u32);
            }
        }
        outs.push(out);
    }
    let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
    assert_eq!(at, None, "first output that differs");
    Ok(())
}

// The window attention against the stock kernels: windows that keep scores in threadgroup memory and
// windows that tile them, head dims that leave lanes and slices idle, with and without sinks (one -inf),
// fed in chunks until the cache ring wraps more than once.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_window_attention_matches_the_stock_kernels() -> Result<()> {
    use crate::{CausalAttention, Device};
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    for (window, dim, sinks) in [
        (13usize, 72usize, &[][..]),
        (128, 40, &[0.5f32, f32::NEG_INFINITY, 3., -1.][..]),
        (129, 160, &[][..]),
        (300, 64, &[1.5, -2., f32::NEG_INFINITY, 0.][..]),
    ] {
        let mut outs = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let plan = CausalAttention::prepare(Device::Metal, [4, 2], dim, window, 40, sinks);
            STOCK_COPY.set(false);
            let mut plan = plan?;
            let mut out = Vec::new();
            let mut cursor = 0;
            for rows in [1usize, 5, 37, 40, 1, 33, 40, 40, 40, 40, 40, 40, 7] {
                let q: Vec<_> = (0..rows * 4 * dim)
                    .map(|i| sample(cursor * 4 * dim + i, 1))
                    .collect();
                let k: Vec<_> = (0..rows * 2 * dim)
                    .map(|i| sample(cursor * 2 * dim + i, 2))
                    .collect();
                let v: Vec<_> = (0..rows * 2 * dim)
                    .map(|i| sample(cursor * 2 * dim + i, 3))
                    .collect();
                let mut y = vec![0f32; rows * 4 * dim];
                plan.run_into(&q, &k, &v, &mut y)?;
                out.extend(y.iter().map(|v| v.to_bits()));
                cursor += rows;
            }
            outs.push(out);
        }
        let at = outs[0].iter().zip(&outs[1]).position(|(a, b)| a != b);
        assert_eq!(
            at.map(|i| (i / (4 * dim), i % (4 * dim))),
            None,
            "window {window}, dim {dim}: first (row, column) that differs"
        );
    }
    Ok(())
}

// Split-key decode and decode_vector against the stock kernels, under the TENSIL_DECODE_SPLIT the process
// started with (both are read once per process); without it, or without Apple7, it checks nothing. Rising
// scores make later keys rescale earlier ones; poked keys score -inf for a whole split or block, or NaN.
// A BF16-input plan fuses one-row attention past 1024 keys, where decode_vector carries its running max.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_split_decode_matches_the_stock_kernels() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor, WorkingPrecision};
    if !tensil_metal_decode_split() {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let sample = |i: usize, salt: usize| {
        let x = (i as u32 ^ salt as u32).wrapping_mul(0x9e3779b1);
        let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
        (x >> 8) as f32 / 4194304. - 2.
    };
    let ninf = f32::NEG_INFINITY;
    for (precision, max_keys, counts) in [
        (
            WorkingPrecision::F32,
            513,
            &[33usize, 64, 65, 255, 481, 513][..],
        ),
        (
            WorkingPrecision::Bf16Inputs,
            2100,
            &[1024, 1025, 2047, 2048, 2049][..],
        ),
    ] {
        let rows = Dim::dynamic(1..=8)?;
        let keys = Dim::dynamic(1..=max_keys)?;
        let (q, k, v) = (
            Input::new((rows, 1536))?,
            Input::new((rows, 256))?,
            Input::new((rows, 256))?,
        );
        let mut plans = Vec::new();
        for stock in [true, false] {
            STOCK_COPY.set(stock);
            let mut ws = device.workspace_with(precision)?;
            let mut outputs = Outputs::new();
            let (kc, ko) = Tensor::input(&k).append_rows(keys, &mut outputs)?;
            let (vc, vo) = Tensor::input(&v).append_rows(keys, &mut outputs)?;
            let qt = (&Tensor::input(&q) * 1.)
                .reshape((rows, 2, 6, 128))?
                .permute([1, 2, 0, 3])?;
            let kt = kc.reshape((keys, 2, 1, 128))?.permute([1, 2, 3, 0])?;
            let vt = vc.reshape((keys, 2, 1, 128))?.permute([1, 2, 0, 3])?;
            let p = (&qt.matmul(&kt)? * 0.125).mask_causal()?.softmax(3)?;
            let y = outputs.request(
                &p.matmul(&vt)?
                    .permute([2, 0, 1, 3])?
                    .reshape((rows, 1536))?,
            );
            let plan = outputs.prepare(&mut ws);
            STOCK_COPY.set(false);
            plans.push((plan?, ws, ko, vo, y));
        }
        let cases = counts.iter().flat_map(|&c| {
            [
                (c, false, vec![], 0f32),
                (c, true, vec![], 0.),
                (c, false, (0..32).collect::<Vec<_>>(), ninf),
                (c, false, (0..c).step_by(32).collect(), ninf),
                (c, false, vec![c / 2], f32::NAN),
            ]
        });
        for (count, rising, mask, poke) in cases {
            let cached = count - 1;
            let query = |i: usize| match () {
                _ if !mask.is_empty() && i.is_multiple_of(128) => 1.,
                _ if rising => 0.1 + sample(i, count ^ 0x11).abs() / 2.,
                _ => sample(i, count ^ 0x11),
            };
            let key = |i: usize| match () {
                _ if i.is_multiple_of(128) && mask.contains(&(i / 256)) => poke,
                _ if rising => sample(i, count ^ 0x22) / 8. + (i / 256) as f32 * 0.002,
                _ => sample(i, count ^ 0x22),
            };
            let value = |i: usize| sample(i, count ^ 0x33);
            let mut outs = Vec::new();
            for (plan, ws, ko, vo, y) in plans.iter_mut() {
                let (mut qb, mut kb, mut vb) =
                    (q.reserve(device)?, k.reserve(device)?, v.reserve(device)?);
                let (mut kcb, mut vcb, mut yb) =
                    (ko.reserve(device)?, vo.reserve(device)?, y.reserve(device)?);
                qb.fill([1, 1536], query)?;
                kcb.fill([cached, 256], key)?;
                vcb.fill([cached, 256], value)?;
                kb.fill([1, 256], |i| key(cached * 256 + i))?;
                vb.fill([1, 256], |i| value(cached * 256 + i))?;
                device.bf16_route(true);
                plan.run(
                    ws,
                    [q.bind(&qb), k.bind(&kb), v.bind(&vb)],
                    [ko.bind(&mut kcb), vo.bind(&mut vcb), y.bind(&mut yb)],
                )?;
                let route = device.bf16_route(true).unwrap();
                if tensil_metal_split_kernels() == 3 {
                    for field in ["\"decode_vector\":1", "\"split\":0", "\"unsplit\":0"] {
                        assert!(route.contains(field), "{count} keys: {route}");
                    }
                }
                outs.push((
                    yb.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    route.contains("\"decode_split_dispatches\":1"),
                ));
            }
            assert!(
                outs[0].1 == outs[1].1,
                "{count} keys: split dispatch differs"
            );
            let at = outs[0].0.iter().zip(&outs[1].0).position(|(a, b)| a != b);
            assert_eq!(
                at,
                None,
                "{precision:?}, {count} keys, rising {rising}, mask {:?}..: first channel that differs",
                &mask[..mask.len().min(2)]
            );
        }
    }
    Ok(())
}

#[cfg(all(test, tensil_cubecl))]
// Every row normalization against the stock kernel, in groups of 3 and whole rows, with normal, subnormal
// and huge epsilons. Rows hold zeros, subnormals, infinities, NaN, and values close enough to keep the
// centring anchor.
#[test]
fn generated_normalization_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Norm, RowInput, RowProgram};
    let device = Device::Metal;
    #[rustfmt::skip]
    let rows = [
        0., -0., 0., 1e-40, -1e-40, 2e-40, 3., 4., 5., 1e30, -2e30, 3e30,
        1000.1, 1000.2, 1000.3, 1000.4, 999.9, 1000., 1e-45, 0., -1e-45, 7., 7., 7.,
        f32::INFINITY, 1., 2., f32::NAN, 1., 2., f32::NEG_INFINITY, f32::INFINITY, 0., 1.5, 1.25, 1.75,
        -3., -3.5, -2.5, 3e-39, 2e-39, 4e-39, 65504., 1., -1., 0.1, 0.2, 0.3,
        -2., -1.63, -1.26, -0.89, -0.52, -0.15, 0.22, 0.59, 0.96, 1.33, 1.7, 2.07,
    ];
    let xs = RowInput::matrix(1..=5, 12)?;
    let mut x = device.reserve_io(60)?;
    x.fill(60, |i| rows[i])?;
    for kind in [Norm::Rms, Norm::Centered, Norm::L2] {
        for group in [3, 12] {
            for eps in [1e-5, 1e-41, 1e30] {
                let mut runs = Vec::new();
                for stock in [true, false] {
                    STOCK_COPY.set(stock);
                    let mut ws = device.workspace()?;
                    let plan = RowProgram::new(&xs)
                        .and_then(|p| p.normalize(kind, group, eps)?.prepare(&mut ws, usize::MAX));
                    STOCK_COPY.set(false);
                    let plan = plan?;
                    let mut y = device.reserve_io::<f32>(60)?;
                    plan.run_bound_into(&mut ws, [xs.bind_arg(&x)], &mut y)?;
                    runs.push(y.read()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                }
                assert_eq!(runs[0], runs[1], "{kind:?} group {group} eps {eps}");
            }
        }
    }
    Ok(())
}

// Every row indexing operation against the stock kernel: checked and proven gathers of 4-, 2- and 1-byte
// elements, sorted search both ways, the five scatters by index (with an out-of-range index too) and by
// slice, masked scatter, masked argmax, which meets masked NaNs of both signs after masked numbers, and
// unique values and counts, truncated and not, on rows with three NaNs, a repeated 2 and both zero signs.
// Values hold NaN, ±0, ±inf and subnormals.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_indexing_matches_the_stock_kernel() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, RowInput, RowProgram, Scatter, Tensor};
    let device = Device::Metal;
    let values = [
        f32::NAN,
        0.,
        -0.,
        1e-40,
        -1e-40,
        2.,
        2.,
        -3.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        7.5,
        1e30,
    ];
    let xslot = RowInput::matrix(1..=4, 9)?;
    let j = RowInput::matrix(1..=4, 5)?;
    let v = RowInput::matrix(1..=4, 5)?;
    let m = RowInput::matrix(1..=4, 9)?;
    let mut x = device.reserve_io(36)?;
    x.fill(36, |i| values[(i * 5 + i / 9) % values.len()])?;
    let mut good = device.reserve_io(20)?;
    good.fill(20, |i| [3u32, 0, 8, 3, 5][i % 5] ^ ((i as u32 / 5) & 1))?;
    let mut bad = device.reserve_io(20)?;
    bad.fill(20, |i| if i == 13 { 9 } else { (i % 9) as u32 })?;
    let mut updates = device.reserve_io(20)?;
    updates.fill(20, |i| {
        values[(i * 7 + 3) % values.len()] * if i % 3 == 0 { -1. } else { 0.5 }
    })?;
    let mut masks = device.reserve_io(36)?;
    masks.fill(36, |i| u8::from(i % 4 == 1 || i % 7 == 0))?;
    macro_rules! case {
        ($what:expr, $prog:expr, [$($b:expr),*], $out:ty, $key:expr) => {{
            let mut runs = Vec::new();
            for stock in [true, false] {
                STOCK_COPY.set(stock);
                let mut ws = device.workspace()?;
                let plan = (|| -> Result<_> { $prog?.prepare(&mut ws, usize::MAX) })();
                STOCK_COPY.set(false);
                let plan = plan?;
                let mut y = device.reserve_io::<$out>(36)?;
                let run = plan.run_bound_into(&mut ws, [$($b),*], &mut y);
                runs.push(run.and_then(|()| Ok(y.read()?.iter().map($key).collect::<Vec<u32>>())));
            }
            assert_eq!(runs[0], runs[1], "{}", $what);
        }};
    }
    let row = || RowProgram::new(&xslot);
    let f = |v: &f32| v.to_bits();
    for ids in [&good, &bad] {
        let b = [xslot.bind_arg(&x), j.bind_arg(ids)];
        case!("gather f32", row()?.take_along(&j), [b[0], b[1]], f32, f);
        case!(
            "gather u16",
            row()?.cast::<u16>().take_along(&j),
            [b[0], b[1]],
            u16,
            |&v: &u16| v.into()
        );
        case!(
            "gather u8",
            row()?.cast::<u8>().take_along(&j),
            [b[0], b[1]],
            u8,
            |&v: &u8| v.into()
        );
        for op in [
            Scatter::Replace,
            Scatter::Add,
            Scatter::Product,
            Scatter::Minimum,
            Scatter::Maximum,
        ] {
            let three = [b[0], b[1], v.bind_arg(&updates)];
            case!(
                format!("scatter {op:?}"),
                row()?.scatter(op, &j, &v),
                [three[0], three[1], three[2]],
                f32,
                f
            );
        }
    }
    let mut dup = device.reserve_io(36)?;
    dup.fill(36, |i| values[[0, 5, 0, 2, 1, 5, 0, 4, 3][(i + i / 9) % 9]])?;
    for capacity in [3, 9] {
        let b = [xslot.bind_arg(&dup)];
        case!(
            format!("unique {capacity}"),
            row()?.unique(capacity, 9.5).map(|p| p.0),
            [b[0]],
            f32,
            f
        );
        case!(
            "unique count",
            row()?.unique(capacity, 9.5).map(|p| p.1),
            [b[0]],
            u32,
            |&v: &u32| v
        );
    }
    case!(
        "sort both ways",
        row()?.sort(true),
        [xslot.bind_arg(&x)],
        f32,
        f
    );
    for right in [false, true] {
        let b = [xslot.bind_arg(&x), v.bind_arg(&updates)];
        case!(
            format!("searchsorted {right}"),
            row()?.sort(false)?.searchsorted(&v, right),
            [b[0], b[1]],
            u32,
            |&v: &u32| v
        );
    }
    for (start, step) in [(0, 2), (8, -2), (3, 1)] {
        for op in [
            Scatter::Replace,
            Scatter::Add,
            Scatter::Product,
            Scatter::Minimum,
            Scatter::Maximum,
        ] {
            let b = [xslot.bind_arg(&x), v.bind_arg(&updates)];
            case!(
                format!("slice {op:?} {start} {step}"),
                row()?.slice_update(op, start, step, &v),
                [b[0], b[1]],
                f32,
                f
            );
        }
    }
    let b = [xslot.bind_arg(&x), m.bind_arg(&masks), v.bind_arg(&updates)];
    case!(
        "masked scatter",
        row()?.masked_scatter(&m, &v),
        [b[0], b[1], b[2]],
        f32,
        f
    );

    let rows = Dim::dynamic(1..=4)?;
    let scores = Input::new((rows, 9))?;
    let allowed = Input::<2, u8>::new((rows, 9))?;
    let mut runs = Vec::new();
    for stock in [true, false] {
        STOCK_COPY.set(stock);
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&scores).argmax_where(1, &Tensor::input(&allowed))?);
        let plan = outputs.prepare(&mut ws);
        STOCK_COPY.set(false);
        let plan = plan?;
        let (mut sb, mut ab, mut yb) = (
            scores.reserve(device)?,
            allowed.reserve(device)?,
            y.reserve(device)?,
        );
        sb.fill([4, 9], |i| match (i * 7 + 1) % values.len() {
            0 if i / 9 == 3 => -f32::NAN,
            k => values[k],
        })?;
        ab.fill([4, 9], |i| u8::from(i % 4 == 1 || i % 7 == 0 || i >= 27))?;
        plan.run(
            &mut ws,
            (scores.bind(&sb), allowed.bind(&ab)),
            [y.bind(&mut yb)],
        )?;
        runs.push(yb.read()?.to_vec());
    }
    assert_eq!(runs[0], runs[1], "argmax_where");
    Ok(())
}

fn generated_by_default(cols: u32) -> bool {
    #[cfg(test)]
    if FAIL_SOURCE.get() == Some(c"project_mx_vec") {
        return cols != 0;
    }
    cols == 1 && unsafe { tensil_metal_apple8_only() }
}

// The generated E1 and E3 row kernels at the Qwen2.5-1.5B sites they qualified at; a model gate turns
// them on.
pub(crate) fn elementwise_rows() -> bool {
    #[cfg(test)]
    if let Some(on) = ELEMENTWISE_ROWS.get() {
        return on;
    }
    false
}

#[cfg(test)]
thread_local!(pub(crate) static ELEMENTWISE_ROWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

// TENSIL_M2_EMBEDDING=stock keeps the 10-core M2's hand-written embedding; any other value fails its preparation.
fn m2_embedding_stock() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M2_EMBEDDING").map(|v| v == "stock")) {
        Some(false) => Err(Error::Unsupported("TENSIL_M2_EMBEDDING: expected stock")),
        Some(true) => Ok(true),
        None => Ok(false),
    }
}

#[cfg(not(tensil_cubecl))]
const M5_DECODE_GEMV: bool = false;

#[cfg(not(tensil_cubecl))]
fn m5_decode_gemv() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M5_DECODE_GEMV").map(|v| v == "stock")) {
        Some(false) => Err(Error::Unsupported("TENSIL_M5_DECODE_GEMV: expected stock")),
        Some(true) => Ok(false),
        None => Ok(M5_DECODE_GEMV
            && m5_40_core()
            && !tensil_metal_capability()
            && !tensil_metal_fuse_residual()
            && std::env::var_os("TENSIL_DECODE_GEMV").is_none()),
    }
}

// Validate the opt-out before checking the GPU so a typo fails on every device.
#[cfg(not(tensil_cubecl))]
fn m5_tile() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    let env = || *SET.get_or_init(|| std::env::var_os("TENSIL_M5_TILE").map(|v| v == "stock"));
    let device = || (tensil_metal_m5_max(), tensil_metal_gpu_cores());
    #[cfg(test)]
    let (env, device) = (
        || M5_TILE.get().unwrap_or_else(env),
        || M5_TILE_GPU.get().unwrap_or_else(device),
    );
    match env() {
        Some(false) => Err(Error::Unsupported("TENSIL_M5_TILE: expected stock")),
        Some(true) => Ok(false),
        None => Ok(device() == (true, 40)),
    }
}

// Stand in for TENSIL_M5_TILE as m5_tile reads it (Some(None) unset, Some(Some(true)) stock, Some(Some(false)) any
// other value) and for the GPU's M5 Max match and core count.
#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(static M5_TILE: std::cell::Cell<Option<Option<bool>>> = const { std::cell::Cell::new(None) });
#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(static M5_TILE_GPU: std::cell::Cell<Option<(bool, u32)>> = const { std::cell::Cell::new(None) });

fn m5_embedding_stock() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M5_EMBEDDING").map(|v| v == "stock")) {
        Some(false) => Err(Error::Unsupported("TENSIL_M5_EMBEDDING: expected stock")),
        Some(true) => Ok(true),
        None => Ok(false),
    }
}

// Only the 10-core base M2 was timed. The 8-core one shares its name and GPU family.
fn m2_defaults() -> bool {
    #[cfg(test)]
    if let Some(on) = M2_DEFAULTS.get() {
        return on;
    }
    static M2: OnceLock<bool> = OnceLock::new();
    *M2.get_or_init(|| unsafe { tensil_metal_m2() })
}

#[cfg(test)]
thread_local!(static M2_CORES: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) });

// Forces the base M2 on or off for a test, as the 10-core part when on; None reads the device.
#[cfg(test)]
pub(crate) fn set_m2(on: Option<bool>) {
    M2_DEFAULTS.set(on);
    M2_CORES.set(on.map(|_| 10));
}

// The conv2d specs raced on the 10-core base M2: fixed batch, input [C, H, W], filter [O, C/groups, Kh, Kw], output
// [Oh, Ow], groups, then stride and padding on both axes, dilation 1, and whether the generated kernel won. The one
// neutral spec, T1 seed 27, is generated only under TENSIL_M2_CONV=generated.
static M2_CONV: [(usize, [u32; 3], [u32; 4], [u32; 2], u32, u64, u64, bool); 50] = [
    (2, [4, 6, 10], [32, 4, 3, 3], [6, 10], 1, 1, 1, true),
    (2, [32, 6, 10], [32, 32, 3, 3], [6, 10], 1, 1, 1, true),
    (2, [64, 6, 10], [64, 64, 3, 3], [6, 10], 1, 1, 1, true),
    (2, [96, 6, 10], [32, 96, 3, 3], [6, 10], 1, 1, 1, true),
    (2, [64, 6, 10], [32, 64, 3, 3], [6, 10], 1, 1, 1, true),
    (2, [32, 6, 10], [4, 32, 3, 3], [6, 10], 1, 1, 1, true),
    (2, [32, 6, 10], [32, 32, 3, 3], [3, 5], 1, 2, 1, true),
    (2, [96, 6, 10], [32, 96, 1, 1], [6, 10], 1, 1, 0, true),
    (2, [64, 6, 10], [32, 64, 1, 1], [6, 10], 1, 1, 0, true),
    (2, [32, 3, 5], [64, 32, 3, 3], [3, 5], 1, 1, 1, true),
    (2, [64, 3, 5], [64, 64, 3, 3], [3, 5], 1, 1, 1, true),
    (2, [128, 3, 5], [64, 128, 3, 3], [3, 5], 1, 1, 1, true),
    (2, [96, 3, 5], [64, 96, 3, 3], [3, 5], 1, 1, 1, true),
    (2, [32, 3, 5], [64, 32, 1, 1], [3, 5], 1, 1, 0, true),
    (2, [64, 3, 5], [64, 64, 1, 1], [3, 5], 1, 1, 0, true),
    (2, [128, 3, 5], [64, 128, 1, 1], [3, 5], 1, 1, 0, true),
    (2, [96, 3, 5], [64, 96, 1, 1], [3, 5], 1, 1, 0, true),
    (1, [4, 6, 10], [64, 4, 3, 3], [6, 10], 1, 1, 1, true),
    (1, [64, 6, 10], [64, 64, 3, 3], [6, 10], 1, 1, 1, true),
    (1, [64, 12, 20], [64, 64, 3, 3], [12, 20], 1, 1, 1, true),
    (1, [64, 12, 20], [32, 64, 3, 3], [12, 20], 1, 1, 1, true),
    (1, [32, 12, 20], [32, 32, 3, 3], [12, 20], 1, 1, 1, true),
    (1, [32, 12, 20], [3, 32, 3, 3], [12, 20], 1, 1, 1, true),
    (1, [64, 12, 20], [32, 64, 1, 1], [12, 20], 1, 1, 0, true),
    (1, [6, 1, 4], [6, 1, 1, 4], [1, 1], 6, 1, 0, false),
    (2, [4, 64, 64], [32, 4, 3, 3], [64, 64], 1, 1, 1, true),
    (2, [32, 64, 64], [32, 32, 3, 3], [64, 64], 1, 1, 1, true),
    (2, [32, 64, 64], [32, 32, 3, 3], [32, 32], 1, 2, 1, true),
    (2, [32, 32, 32], [64, 32, 3, 3], [32, 32], 1, 1, 1, true),
    (2, [64, 32, 32], [64, 64, 3, 3], [32, 32], 1, 1, 1, true),
    (2, [32, 32, 32], [64, 32, 1, 1], [32, 32], 1, 1, 0, true),
    (2, [64, 32, 32], [64, 64, 1, 1], [32, 32], 1, 1, 0, true),
    (2, [128, 32, 32], [64, 128, 3, 3], [32, 32], 1, 1, 1, true),
    (2, [128, 32, 32], [64, 128, 1, 1], [32, 32], 1, 1, 0, true),
    (2, [96, 32, 32], [64, 96, 3, 3], [32, 32], 1, 1, 1, true),
    (2, [96, 32, 32], [64, 96, 1, 1], [32, 32], 1, 1, 0, true),
    (2, [64, 64, 64], [64, 64, 3, 3], [64, 64], 1, 1, 1, true),
    (2, [96, 64, 64], [32, 96, 3, 3], [64, 64], 1, 1, 1, true),
    (2, [96, 64, 64], [32, 96, 1, 1], [64, 64], 1, 1, 0, true),
    (2, [64, 64, 64], [32, 64, 3, 3], [64, 64], 1, 1, 1, true),
    (2, [64, 64, 64], [32, 64, 1, 1], [64, 64], 1, 1, 0, true),
    (2, [32, 64, 64], [4, 32, 3, 3], [64, 64], 1, 1, 1, true),
    (1, [4, 64, 64], [4, 4, 1, 1], [64, 64], 1, 1, 0, true),
    (1, [4, 64, 64], [64, 4, 3, 3], [64, 64], 1, 1, 1, true),
    (1, [64, 64, 64], [64, 64, 3, 3], [64, 64], 1, 1, 1, true),
    (1, [64, 128, 128], [64, 64, 3, 3], [128, 128], 1, 1, 1, true),
    (1, [64, 128, 128], [32, 64, 3, 3], [128, 128], 1, 1, 1, true),
    (1, [32, 128, 128], [32, 32, 3, 3], [128, 128], 1, 1, 1, true),
    (1, [64, 128, 128], [32, 64, 1, 1], [128, 128], 1, 1, 0, true),
    (1, [32, 128, 128], [3, 32, 3, 3], [128, 128], 1, 1, 1, true),
];

// TENSIL_M2_CONV=generated takes the generated conv2d for every spec in M2_CONV on the base M2, the 8-core part
// included by the caller's choice, and fails preparation when Metal can't build it. TENSIL_M2_CONV=stock keeps the
// hand-written conv2d. Unset, the 10-core base M2 takes the specs that won and keeps stock when it can't build them.
fn m2_conv() -> Result<Option<bool>> {
    #[cfg(test)]
    if let Some(mode) = CONV_MODE.get() {
        return Ok(mode);
    }
    static SET: OnceLock<Option<Option<bool>>> = OnceLock::new();
    let mode = SET.get_or_init(|| {
        std::env::var_os("TENSIL_M2_CONV").map(|v| match v.to_str() {
            Some("generated") => Some(true),
            Some("stock") => Some(false),
            _ => None,
        })
    });
    match mode {
        Some(None) => Err(Error::Unsupported(
            "TENSIL_M2_CONV: expected generated or stock",
        )),
        Some(mode) => Ok(*mode),
        None => Ok(None),
    }
}

#[cfg(test)]
thread_local!(static CONV_MODE: std::cell::Cell<Option<Option<bool>>> = const { std::cell::Cell::new(None) });

// The matmul layouts whose matmul_tiled won bundle 2 r1 on the 10-core base M2: shape, contraction width, then the
// lhs and rhs strides in elements, as experiments/diffusion's attention folds them. The 64×64 latent's U-Net self
// QKᵀ, then the VAE's QKᵀ and PV.
static M2_MATMUL: [(&[u32], u32, &[u32], &[u32]); 3] = [
    (
        &[2, 8, 1024, 1024],
        8,
        &[65536, 8, 64, 1],
        &[65536, 8, 1, 64],
    ),
    (&[1, 4096, 4096], 64, &[262144, 64, 1], &[262144, 1, 64]),
    (&[1, 4096, 64], 4096, &[16777216, 4096, 1], &[262144, 64, 1]),
];

fn measured_matmul(s: &crate::rows::RunSize) -> bool {
    let r = s.rank as usize;
    M2_MATMUL.iter().any(|&(shape, width, lhs, rhs)| {
        shape.len() == r
            && s.shape[..r] == *shape
            && s.width == width
            && s.strides[..r] == *lhs
            && s.rhs_strides[..r] == *rhs
    })
}

#[cfg(test)]
thread_local!(static DECODE_ROWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

fn m2_decode_rows() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    let setting =
        *SET.get_or_init(|| std::env::var_os("TENSIL_M2_DECODE_ROWS").map(|v| v == "stock"));
    #[cfg(test)]
    let setting = DECODE_ROWS.get().or(setting);
    match setting {
        Some(false) => Err(Error::Unsupported("TENSIL_M2_DECODE_ROWS: expected stock")),
        Some(true) => Ok(false),
        None => Ok(m2_10_core()),
    }
}

// Unset, the 10-core base M2 takes matmul_tiled for the layouts in M2_MATMUL and keeps stock when it can't build it.
// TENSIL_M2_MATMUL=stock keeps the stock matmul_dense.
fn m2_matmul_stock() -> Result<bool> {
    #[cfg(test)]
    if let Some(stock) = MATMUL_STOCK.get() {
        return Ok(stock);
    }
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M2_MATMUL").map(|v| v == "stock")) {
        Some(false) => Err(Error::Unsupported("TENSIL_M2_MATMUL: expected stock")),
        Some(true) => Ok(true),
        None => Ok(false),
    }
}

// TENSIL_M2_DECODE_TILE=stock keeps the stock tile for one-row Q, K, V, O and the head; any other value fails their
// preparation.
#[cfg(not(tensil_cubecl))]
fn m2_decode_tile_stock() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    let env =
        || *SET.get_or_init(|| std::env::var_os("TENSIL_M2_DECODE_TILE").map(|v| v == "stock"));
    #[cfg(test)]
    let set = DECODE_TILE.get().unwrap_or_else(env);
    #[cfg(not(test))]
    let set = env();
    match set {
        Some(false) => Err(Error::Unsupported("TENSIL_M2_DECODE_TILE: expected stock")),
        Some(true) => Ok(true),
        None => Ok(false),
    }
}

// Stands in for TENSIL_M2_DECODE_TILE as m2_decode_tile_stock reads it: Some(None) unset, Some(Some(true)) stock,
// Some(Some(false)) any other value.
#[cfg(all(test, not(tensil_cubecl)))]
thread_local!(pub(crate) static DECODE_TILE: std::cell::Cell<Option<Option<bool>>> = const { std::cell::Cell::new(None) });

#[derive(Clone, Copy, PartialEq)]
enum ViewMode {
    Stock,
    Rope,
    Default,
}

fn m2_view_mode() -> Result<ViewMode> {
    #[cfg(test)]
    if let Some(stock) = VIEW_STOCK.get() {
        return Ok(if stock {
            ViewMode::Stock
        } else {
            ViewMode::Default
        });
    }
    static SET: OnceLock<Option<ViewMode>> = OnceLock::new();
    SET.get_or_init(|| match std::env::var_os("TENSIL_M2_VIEW") {
        Some(v) if v == "stock" => Some(ViewMode::Stock),
        Some(v) if v == "rope" => Some(ViewMode::Rope),
        Some(_) => None,
        None => Some(ViewMode::Default),
    })
    .ok_or(Error::Unsupported("TENSIL_M2_VIEW: expected stock or rope"))
}

#[cfg(test)]
thread_local!(static VIEW_STOCK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

#[cfg(test)]
thread_local!(static MATMUL_STOCK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

// Validate the opt-out before checking the GPU so a typo fails on every device.
pub(crate) fn m5_residual_add() -> Result<bool> {
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    match SET.get_or_init(|| std::env::var_os("TENSIL_M5_RESIDUAL_ADD").map(|v| v == "stock")) {
        Some(false) => return Err(Error::Unsupported("TENSIL_M5_RESIDUAL_ADD: expected stock")),
        Some(true) => return Ok(false),
        None => {}
    }
    Ok(m5_40_core())
}

fn m5_40_core() -> bool {
    let device = || (tensil_metal_m5_max(), tensil_metal_gpu_cores());
    #[cfg(test)]
    let device = || M5_RESIDUAL_ADD.get().unwrap_or_else(device);
    device() == (true, 40)
}

#[cfg(test)]
thread_local!(static M5_RESIDUAL_ADD: std::cell::Cell<Option<(bool, u32)>> = const { std::cell::Cell::new(None) });

fn measured_m2(base: bool, cores: u32) -> bool {
    base && cores == 10
}

fn m2_10_core() -> bool {
    #[cfg(test)]
    let cores = M2_CORES.get().unwrap_or_else(|| tensil_metal_gpu_cores());
    #[cfg(not(test))]
    let cores = tensil_metal_gpu_cores();
    measured_m2(m2_defaults(), cores)
}

#[cfg(test)]
#[test]
fn m2_10_core_requires_the_measured_gpu() {
    for (base, cores, eligible) in [
        (false, 10, false),
        (true, 0, false),
        (true, 8, false),
        (true, 10, true),
        (true, 12, false),
    ] {
        M2_DEFAULTS.set(Some(base));
        M2_CORES.set(Some(cores));
        assert_eq!(m2_10_core(), eligible);
    }
    M2_CORES.set(None);
    M2_DEFAULTS.set(None);
}

// Plain Metal: the 10-core M2 takes the generated embedding only for one row of the BF16 [151936, 1536] table,
// with each BF16 weight widened exactly, and the row index error past the vocabulary.
#[cfg(all(test, not(tensil_cubecl)))]
#[test]
fn m2_embedding_takes_only_the_raced_rows() -> Result<()> {
    const CHILD: &str = "TENSIL_TEST_M2_EMBEDDING";
    let Ok(case) = std::env::var(CHILD) else {
        for (case, setting) in [
            ("m2", None),
            ("source", None),
            ("stock", Some("stock")),
            ("bogus", Some("bogus")),
            ("eight", None),
            ("other", None),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["metal::m2_embedding_takes_only_the_raced_rows", "--exact"])
                .env(CHILD, case)
                .env("TENSIL_METAL_ROUTE", "generic")
                .env_remove("TENSIL_M2_EMBEDDING");
            if let Some(setting) = setting {
                child.env("TENSIL_M2_EMBEDDING", setting);
            }
            let out = child.output().unwrap();
            let log = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && log.contains("1 passed"),
                "{case} {setting:?}: {log}{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return Ok(());
    };
    M2_DEFAULTS.set(Some(case != "other"));
    M2_CORES.set(Some(if case == "eight" { 8 } else { 10 }));
    check_embedding_rows(&case, "TENSIL_M2_EMBEDDING: expected stock")
}

#[cfg(all(test, not(tensil_cubecl)))]
#[test]
fn m5_embedding_takes_only_the_raced_rows() -> Result<()> {
    const CHILD: &str = "TENSIL_TEST_M5_EMBEDDING";
    let Ok(case) = std::env::var(CHILD) else {
        // The route and TENSIL_M5_EMBEDDING are read once per process.
        for (case, route, setting) in [
            ("m5", "m5max", None),
            ("source", "m5max", None),
            ("stock", "m5max", Some("stock")),
            ("bogus", "m5max", Some("bogus")),
            ("stock", "m1max", None),
            ("stock", "m1max", Some("bogus")),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["metal::m5_embedding_takes_only_the_raced_rows", "--exact"])
                .env(CHILD, case)
                .env("TENSIL_METAL_ROUTE", route)
                .env_remove("TENSIL_M2_EMBEDDING")
                .env_remove("TENSIL_M5_EMBEDDING");
            if let Some(setting) = setting {
                child.env("TENSIL_M5_EMBEDDING", setting);
            }
            let out = child.output().unwrap();
            let log = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && log.contains("1 passed"),
                "{case} {route} {setting:?}: {log}{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return Ok(());
    };
    check_embedding_rows(&case, "TENSIL_M5_EMBEDDING: expected stock")
}

#[cfg(all(test, not(tensil_cubecl)))]
fn check_embedding_rows(case: &str, setting_error: &'static str) -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let weight = |i: usize| ((i as u32).wrapping_mul(0x9e37_79b1) >> 16) as u16 & 0xbfff;
    let ids = Input::new([Dim::dynamic(1..=512)?])?;
    let fallbacks = || {
        let route = bf16_route(true);
        let (_, map) = route.split_once("\"implementation_fallbacks\":{").unwrap();
        let map = map.split_once('}').unwrap().0;
        map.split(',')
            .find_map(|e| e.strip_prefix("\"embedding\":"))
            .map_or(0, |n| n.parse::<usize>().unwrap())
    };
    // Prepares one plan for a `vocab`-row table and runs it at each row count; `generated` gives the row counts
    // that must bind the generated kernel.
    let check = |vocab: usize, runs: &[usize], generated: &[usize], fallback: bool| -> Result<()> {
        let table = Linear::dense_bf16([vocab, 1536], (0..vocab * 1536).map(weight).collect())?;
        let mut outputs = Outputs::new();
        let out = outputs.request(&Tensor::input(&ids).embedding(&table)?);
        let mut ws = device.workspace()?;
        let before = fallbacks();
        if case == "source" {
            FAIL_SOURCE.set(Some(c"embedding"));
        }
        let plan = outputs.prepare(&mut ws);
        if case == "bogus" {
            assert_eq!(plan.err(), Some(Error::Unsupported(setting_error)));
            return Ok(());
        }
        let plan = plan?;
        assert_eq!(
            fallbacks() - before,
            usize::from(fallback),
            "{vocab} fallback"
        );
        let id = |i: usize| (vocab - 1 - i * 7919 % vocab) as u32;
        for &n in runs {
            let map = if generated.contains(&n) {
                "[0,1]"
            } else {
                "[1,0]"
            };
            let (mut xb, mut dst) = (ids.reserve(device)?, out.reserve(device)?);
            xb.fill([n], id)?;
            plan.run(&mut ws, [ids.bind(&xb)], [out.bind(&mut dst)])?;
            assert!(
                bf16_route(true).contains(&format!(
                    r#""implementations":{{"kernel:embedding":{map}}}"#
                )),
                "{vocab} {n}"
            );
            let want: Vec<u32> = (0..n * 1536)
                .map(|i| u32::from(weight(id(i / 1536) as usize * 1536 + i % 1536)) << 16)
                .collect();
            let got: Vec<u32> = dst.read()?.iter().map(|v| v.to_bits()).collect();
            assert!(got == want, "{vocab} {n} bits");
            xb.fill([n], |i| if i + 1 == n { vocab as u32 } else { id(i) })?;
            let ran = plan.run(&mut ws, [ids.bind(&xb)], [out.bind(&mut dst)]);
            assert_eq!(
                ran.err(),
                Some(crate::rows::CHECKED_INDEX_ERROR),
                "{vocab} {n}"
            );
            bf16_route(true);
        }
        Ok(())
    };
    let raced: &[usize] = match case {
        "m2" => &[1, 32, 512],
        "m5" => &[1, 32],
        _ => &[],
    };
    check(
        151936,
        &[1, 2, 31, 32, 33, 512, 32, 1],
        raced,
        case == "source",
    )?;
    if case != "bogus" {
        check(97, &[1, 32], &[], false)?;
    }
    Ok(())
}

// Plain Metal chooses per run on the 10-core base M2. A failed source or install keeps stock and counts one fallback.
#[cfg(all(test, tensil_metal_test_hooks, not(tensil_cubecl)))]
#[test]
fn m2_view_shipping_layouts() -> Result<()> {
    use crate::{Device, Dim, Element, Input, Outputs, Tensor};
    unsafe extern "C" {
        safe fn tensil_metal_test_view_fail(fail: bool) -> bool;
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let t = Dim::dynamic(1..=512)?;
    fn run<const R: usize, T: Element, U: Element>(
        (x, y): &(Input<R, T>, Tensor<2, U>),
        shape: [usize; R],
        fill: &dyn Fn(usize) -> T,
        cores: Option<u32>,
        stock: bool,
    ) -> Result<(String, usize, Vec<u8>)> {
        let device = Device::Metal;
        let fallbacks = || {
            let route = bf16_route(true);
            let (_, map) = route.split_once("\"implementation_fallbacks\":{").unwrap();
            let count = map.split_once('}').unwrap().0.split(',');
            count
                .filter_map(|e| e.strip_prefix("\"copy_view\":"))
                .map(|n| n.parse::<usize>().unwrap())
                .sum::<usize>()
        };
        let before = fallbacks();
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let out = outputs.request(y);
        M2_DEFAULTS.set(Some(cores.is_some()));
        M2_CORES.set(cores);
        VIEW_STOCK.set(Some(stock));
        let plan = outputs.prepare(&mut ws);
        VIEW_STOCK.set(None);
        set_m2(None);
        let plan = plan?;
        let fallbacks = fallbacks() - before;
        let (mut xb, mut dst) = (x.reserve(device)?, out.reserve(device)?);
        xb.fill(shape, fill)?;
        plan.run(&mut ws, [x.bind(&xb)], [out.bind(&mut dst)])?;
        let route = bf16_route(true);
        let (_, kernels) = route.split_once("\"implementations\":").unwrap();
        let kernels = kernels[..=kernels.find('}').unwrap()].to_string();
        Ok((kernels, fallbacks, crate::rows::bytes(dst.read()?).to_vec()))
    }
    fn check<const R: usize, T: Element, U: Element>(
        case: &(Input<R, T>, Tensor<2, U>),
        shape: impl Fn(usize) -> [usize; R],
        fill: &dyn Fn(usize) -> T,
        rows: &[(usize, bool)],
    ) -> Result<()> {
        const STOCK: &str = r#"{"kernel:copy_view":[1,0]}"#;
        const GENERATED: &str = r#"{"kernel:copy_view":[0,1]}"#;
        for &(n, raced) in rows {
            let at = |cores, stock| run(case, shape(n), fill, cores, stock);
            let (kernels, fallbacks, bits) = at(Some(10), true)?;
            assert_eq!((kernels.as_str(), fallbacks), (STOCK, 0), "{n} opt-out");
            let want = |m: &str, f| (m.to_string(), f, bits.clone());
            let map = if raced { GENERATED } else { STOCK };
            if raced {
                FAIL_SOURCE.set(Some(c"copy_view"));
                let got = at(Some(10), false)?;
                assert!(FAIL_SOURCE.replace(None).is_none(), "{n} source hook");
                assert_eq!(got, want(STOCK, 1), "{n} source");
            }
            assert_eq!(at(Some(10), false)?, want(map, 0), "{n} rows");
            for cores in [Some(8), Some(0), None] {
                assert_eq!(
                    at(cores, false)?,
                    want(STOCK, 0),
                    "{n} rows {cores:?} cores"
                );
            }
            if !raced {
                continue;
            }
            assert!(!tensil_metal_test_view_fail(true));
            let got = at(Some(10), false)?;
            assert!(
                !tensil_metal_test_view_fail(false),
                "{n} install hook unused"
            );
            assert_eq!(got, want(STOCK, 1), "{n} install");
        }
        Ok(())
    }
    let sample = |i: usize| {
        f32::from_bits(match i % 1536 {
            0 => 0,
            1 => 0x8000_0000,
            2 => 0x7f80_0000,
            3 => 0xff80_0000,
            4 => 1,
            5 => 0x807f_ffff,
            6 => 0x7fc1_2345,
            7 => 0xff80_4321,
            _ => (i as u32).wrapping_mul(0x9e37_79b1) & 0xbfff_ffff,
        })
    };
    // Signaling NaNs, which an FP32 load and store could quiet.
    let high = |i: usize| 0xff80_0001 | (i as u32).wrapping_mul(0x9e37_79b1) >> 10;
    let pairs = |heads: usize| -> Result<_> {
        let x = Input::new((t, heads * 128))?;
        let y = Tensor::input(&x)
            .reshape((t, heads, 64, 2, 1))?
            .swap_axes(2, 3)?
            .reshape((t, heads * 128))?;
        Ok((x, y))
    };
    let words = |heads: usize| -> Result<_> {
        let x = Input::<2, u32>::new((t, heads * 128))?;
        let y = Tensor::input(&x)
            .reshape((t, heads, 64, 2, 1))?
            .swap_axes(2, 3)?
            .reshape((t, heads * 128))?;
        Ok((x, y))
    };
    for heads in [12, 2] {
        let shape = |n| [n, heads * 128];
        let rows = [(1, true), (2, false), (32, false)];
        check(&pairs(heads)?, shape, &sample, &rows)?;
        check(&words(heads)?, shape, &high, &rows)?;
    }
    for heads in [4, 16] {
        check(&pairs(heads)?, |n| [n, heads * 128], &sample, &[(1, false)])?;
    }
    let tails = [(1, true), (2, false), (32, true), (33, false), (512, true)];
    let x = Input::new((t, 1536))?;
    check(
        &(x.clone(), Tensor::input(&x).tail(0, 1)?),
        |n| [n, 1536],
        &sample,
        &tails,
    )?;
    let x = Input::<2, u32>::new((t, 1536))?;
    check(
        &(x.clone(), Tensor::input(&x).tail(0, 1)?),
        |n| [n, 1536],
        &high,
        &tails,
    )?;
    let x = Input::new((12, t, 128))?;
    let heads = Tensor::input(&x)
        .reshape((2, 6, t, 128))?
        .move_axis(2, 0)?
        .reshape((t, 1536))?;
    check(
        &(x, heads),
        |n| [12, n, 128],
        &sample,
        &[(1, true), (2, false), (32, false)],
    )?;
    // One prepared plan chooses per run, so a cached choice fails 1 -> 2 -> 1.
    let (x, q) = pairs(12)?;
    let switched = |stock| -> Result<Vec<(String, Vec<u32>)>> {
        let device = Device::Metal;
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let out = outputs.request(&q);
        set_m2(Some(true));
        VIEW_STOCK.set(Some(stock));
        let plan = outputs.prepare(&mut ws);
        VIEW_STOCK.set(None);
        set_m2(None);
        let plan = plan?;
        let mut runs = Vec::new();
        for n in [1, 2, 1] {
            let (mut xb, mut dst) = (x.reserve(device)?, out.reserve(device)?);
            xb.fill([n, 1536], &sample)?;
            plan.run(&mut ws, [x.bind(&xb)], [out.bind(&mut dst)])?;
            let route = bf16_route(true);
            let (_, kernels) = route.split_once("\"implementations\":").unwrap();
            let kernels = kernels[..=kernels.find('}').unwrap()].to_string();
            runs.push((kernels, dst.read()?.iter().map(|v| v.to_bits()).collect()));
        }
        Ok(runs)
    };
    let (generated, stock) = (switched(false)?, switched(true)?);
    let on = |m: &str, run: &(String, Vec<u32>)| {
        (format!(r#"{{"kernel:copy_view":{m}}}"#), run.1.clone())
    };
    assert_eq!(
        stock,
        [
            on("[1,0]", &stock[0]),
            on("[1,0]", &stock[1]),
            on("[1,0]", &stock[2])
        ]
    );
    assert_eq!(
        generated,
        [
            on("[0,1]", &stock[0]),
            on("[1,0]", &stock[1]),
            on("[0,1]", &stock[2])
        ]
    );
    // One tail after 28 sets of Q and K RoPE pairs and heads-out copies.
    let x = Input::new((t, 1536))?;
    let k = Input::new((t, 256))?;
    let h = Input::new((12, t, 128))?;
    let rope = |x: &Input<2>, heads: usize| -> Result<Tensor<2>> {
        Tensor::input(x)
            .reshape((t, heads, 64, 2, 1))?
            .swap_axes(2, 3)?
            .reshape((t, heads * 128))
    };
    let device = Device::Metal;
    for (n, want) in [(1, "[0,85]"), (32, "[84,1]"), (512, "[84,1]")] {
        let mut runs = Vec::new();
        for stock in [false, true] {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let mut ys = Vec::new();
            for _ in 0..28 {
                ys.push(outputs.request(&rope(&x, 12)?));
                ys.push(outputs.request(&rope(&k, 2)?));
                ys.push(
                    outputs.request(
                        &Tensor::input(&h)
                            .reshape((2, 6, t, 128))?
                            .move_axis(2, 0)?
                            .reshape((t, 1536))?,
                    ),
                );
            }
            ys.push(outputs.request(&Tensor::input(&x).tail(0, 1)?));
            set_m2(Some(true));
            VIEW_STOCK.set(Some(stock));
            let plan = outputs.prepare(&mut ws);
            VIEW_STOCK.set(None);
            set_m2(None);
            let plan = plan?;
            let (mut xb, mut kb, mut hb) =
                (x.reserve(device)?, k.reserve(device)?, h.reserve(device)?);
            xb.fill([n, 1536], &sample)?;
            kb.fill([n, 256], &|i| sample(i + 7))?;
            hb.fill([12, n, 128], &|i| sample(i + 11))?;
            let mut dst = ys
                .iter()
                .map(|y| y.reserve(device))
                .collect::<Result<Vec<_>>>()?;
            let mut it = dst.iter_mut();
            let binds: [_; 85] = std::array::from_fn(|i| ys[i].bind(it.next().unwrap()));
            device.bf16_route(true);
            plan.run(&mut ws, [x.bind(&xb), k.bind(&kb), h.bind(&hb)], binds)?;
            let route = bf16_route(true);
            let (_, kernels) = route.split_once("\"implementations\":").unwrap();
            let kernels = kernels[..=kernels.find('}').unwrap()].to_string();
            let bits: Vec<Vec<u32>> = dst
                .iter_mut()
                .map(|d| Ok(d.read()?.iter().map(|v| v.to_bits()).collect()))
                .collect::<Result<_>>()?;
            runs.push((kernels, bits));
        }
        assert_eq!(
            runs[0].0,
            format!(r#"{{"kernel:copy_view":{want}}}"#),
            "{n} rows"
        );
        assert_eq!(
            runs[1].0, r#"{"kernel:copy_view":[85,0]}"#,
            "{n} rows stock"
        );
        assert!(runs[0].1 == runs[1].1, "{n} rows bits");
    }
    Ok(())
}

// Plain Metal: unset, matmul_tiled runs only the three M2_MATMUL layouts, only on the 10-core base M2, with the
// stock bits; a failed source or install keeps stock and counts one fallback. TENSIL_M2_MATMUL=stock keeps stock.
// The bundle 2 cells carry their r1 inputs and reference.c's FNV-1a; every neighbour must stay stock. cubecl keeps
// the generated matmul_dense.
#[cfg(all(test, tensil_metal_test_hooks))]
#[test]
fn matmul_tiled_takes_only_the_measured_layouts() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    #[cfg(tensil_cubecl)]
    if ran_in_isolation("metal::matmul_tiled_takes_only_the_measured_layouts") {
        return Ok(());
    }
    unsafe extern "C" {
        safe fn tensil_metal_test_m2_fail(fail: bool) -> bool;
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    fn sample(i: usize, seed: usize) -> f32 {
        let mut x = (i as u32) ^ (seed as u32 * 65537);
        x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
        x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
        (x >> 8) as f32 / 8388608. - 1.
    }
    const TILED: &str = r#"{"kernel:matmul_tiled":[0,1]}"#;
    const STOCK: &str = r#"{"kernel:matmul_dense":[1,0]}"#;
    // Prepares and runs `y` once as the base M2 with `cores`, or off it with None. Returns the implementations, the
    // matmul_tiled fallbacks counted while preparing, and the FNV-1a of the bits.
    fn run<const R: usize>(
        (a, b, y): &(Input<R>, Input<R>, Tensor<R>),
        seed: usize,
        cores: Option<u32>,
        stock: bool,
    ) -> Result<(String, usize, u64)> {
        let device = Device::Metal;
        let fallbacks = || {
            let route = bf16_route(true);
            let (_, map) = route.split_once("\"implementation_fallbacks\":{").unwrap();
            let count = map.split_once('}').unwrap().0.split(',');
            count
                .filter_map(|e| e.strip_prefix("\"matmul_tiled\":"))
                .map(|n| n.parse::<usize>().unwrap())
                .sum::<usize>()
        };
        let before = fallbacks();
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let out = outputs.request(y);
        M2_DEFAULTS.set(Some(cores.is_some()));
        M2_CORES.set(cores);
        MATMUL_STOCK.set(Some(stock));
        let plan = outputs.prepare(&mut ws);
        MATMUL_STOCK.set(None);
        set_m2(None);
        let plan = plan?;
        let fallbacks = fallbacks() - before;
        let (mut ab, mut bb, mut dst) =
            (a.reserve(device)?, b.reserve(device)?, out.reserve(device)?);
        ab.fill(a.dims().map(Dim::max), |i| sample(i, seed))?;
        bb.fill(b.dims().map(Dim::max), |i| sample(i, seed + 1))?;
        plan.run(&mut ws, [a.bind(&ab), b.bind(&bb)], [out.bind(&mut dst)])?;
        let route = bf16_route(true);
        let (_, kernels) = route.split_once("\"implementations\":").unwrap();
        let kernels = kernels[..=kernels.find('}').unwrap()].to_string();
        let hash = dst.read()?.iter().fold(0xcbf29ce484222325u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3)
        });
        Ok((kernels, fallbacks, hash))
    }
    // `fnv` is reference.c's for a bundle 2 cell, which also gets every core count and both forced failures.
    fn check<const R: usize>(
        name: &str,
        case: Result<(Input<R>, Input<R>, Tensor<R>)>,
        seed: usize,
        tiled: bool,
        fnv: Option<u64>,
    ) -> Result<()> {
        let case = case?;
        let (kernels, fallbacks, bits) = run(&case, seed, Some(10), true)?;
        if cfg!(tensil_cubecl) {
            assert_eq!(kernels, r#"{"kernel:matmul_dense":[0,1]}"#, "{name}");
            assert_eq!(run(&case, seed, Some(10), false)?.0, kernels, "{name}");
            return Ok(());
        }
        assert_eq!((kernels.as_str(), fallbacks), (STOCK, 0), "{name} stock");
        if let Some(fnv) = fnv {
            assert_eq!(bits, fnv, "{name} reference");
        }
        let auto = |cores| run(&case, seed, cores, false);
        let want = |k: &str, f| (k.to_string(), f, bits);
        assert_eq!(
            auto(Some(10))?,
            want(if tiled { TILED } else { STOCK }, 0),
            "{name}"
        );
        if fnv.is_some() {
            for cores in [Some(8), Some(0), Some(12), None] {
                assert_eq!(auto(cores)?, want(STOCK, 0), "{name} {cores:?} cores");
            }
        }
        FAIL_SOURCE.set(Some(c"matmul_tiled"));
        let got = auto(Some(10))?;
        assert_eq!(
            FAIL_SOURCE.replace(None).is_none(),
            tiled,
            "{name} source hook"
        );
        assert_eq!(got, want(STOCK, usize::from(tiled)), "{name} source");
        if tiled {
            assert!(!tensil_metal_test_m2_fail(true));
            let got = auto(Some(10))?;
            assert!(
                !tensil_metal_test_m2_fail(false),
                "{name} install hook unused"
            );
            assert_eq!(got, want(STOCK, 1), "{name} install");
            assert_eq!(auto(Some(10))?, want(TILED, 0), "{name} after");
        }
        Ok(())
    }
    // experiments/diffusion's attention: Q·Kᵀ and P·V for the U-Net, with [n, tokens, heads, width] projections,
    // and for the VAE, with [n, tokens, channels] ones.
    let unet_scores = |n: Dim, h: usize, q: usize, k: usize, d: usize| -> Result<_> {
        let (a, b) = (Input::new((n, q, h, d))?, Input::new((n, k, h, d))?);
        let y = Tensor::input(&a)
            .swap_axes(1, 2)?
            .matmul(&Tensor::input(&b).move_axis(1, 3)?)?;
        Ok((a, b, y))
    };
    let unet_values = |n: Dim, h: usize, q: usize, k: usize, d: usize| -> Result<_> {
        let (a, b) = (Input::new((n, h, q, k))?, Input::new((n, k, h, d))?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b).swap_axes(1, 2)?)?;
        Ok((a, b, y))
    };
    let vae_scores = |n: Dim, t: usize, c: usize| -> Result<_> {
        let (a, b) = (Input::new((n, t, c))?, Input::new((n, t, c))?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b).swap_axes(1, 2)?)?;
        Ok((a, b, y))
    };
    let vae_values = |n: Dim, t: usize, c: usize| -> Result<_> {
        let (a, b) = (Input::new((n, t, t))?, Input::new((n, t, c))?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b))?;
        Ok((a, b, y))
    };
    let fixed = |n: usize| Dim::from(n);
    let dynamic = |n: usize| Dim::dynamic(1..=n).unwrap();
    // Bundle 2 r1's cells in order, seeds 2c+1 and 2c+2. Only 6, 10 and 11 are in M2_MATMUL; 7 and 9 share an output shape.
    let fnv: [u64; 12] = [
        0xd86ac7bf9233cfd9,
        0x7559cccd56cff40a,
        0x22fe40b3b34626ba,
        0x193dae9800f69372,
        0x574dc9a57fdf0e3e,
        0xf2b2fceb66f1a8d0,
        0x4ba892500ae4ead5,
        0x9c2dc55e6015a01b,
        0x937fc7f65e78acf0,
        0xfc13924cb6bdbf8e,
        0xcd515de7bad4f7a1,
        0xe82d59cf247d10d6,
    ];
    for (cell, (q, k)) in [
        (0, (15, 15)),
        (2, (15, 7)),
        (6, (1024, 1024)),
        (8, (1024, 7)),
    ] {
        let s = 2 * cell + 1;
        check(
            &format!("cell {cell}"),
            unet_scores(fixed(2), 8, q, k, 8),
            s,
            cell == 6,
            Some(fnv[cell]),
        )?;
        let s = 2 * cell + 3;
        check(
            &format!("cell {}", cell + 1),
            unet_values(fixed(2), 8, q, k, 8),
            s,
            false,
            Some(fnv[cell + 1]),
        )?;
    }
    for (cell, t) in [(4, 60), (10, 4096)] {
        check(
            &format!("cell {cell}"),
            vae_scores(fixed(1), t, 64),
            2 * cell + 1,
            t == 4096,
            Some(fnv[cell]),
        )?;
        let s = 2 * cell + 3;
        check(
            &format!("cell {}", cell + 1),
            vae_values(fixed(1), t, 64),
            s,
            t == 4096,
            Some(fnv[cell + 1]),
        )?;
    }
    // Neighbours of the table layouts and of cell 9.
    let unet = [("scores", true), ("values", false)];
    for (kind, scores) in unet {
        let case = |n, h, q, k, d| {
            if scores {
                unet_scores(n, h, q, k, d)
            } else {
                unet_values(n, h, q, k, d)
            }
        };
        let k = if scores { 1024 } else { 7 };
        check(
            &format!("unet {kind} dynamic"),
            case(dynamic(2), 8, 1024, k, 8),
            1,
            false,
            None,
        )?;
        for n in [1, 3] {
            check(
                &format!("unet {kind} batch {n}"),
                case(fixed(n), 8, 1024, k, 8),
                1,
                false,
                None,
            )?;
        }
        check(
            &format!("unet {kind} 4 heads"),
            case(fixed(2), 4, 1024, k, 16),
            1,
            false,
            None,
        )?;
        for q in [1023, 1025] {
            let k = if scores { q } else { 7 };
            check(
                &format!("unet {kind} {q} queries"),
                case(fixed(2), 8, q, k, 8),
                1,
                false,
                None,
            )?;
        }
    }
    for k in [6, 8] {
        check(
            &format!("unet values {k} keys"),
            unet_values(fixed(2), 8, 1024, k, 8),
            1,
            false,
            None,
        )?;
    }
    let contiguous = |l: [usize; 4], r: [usize; 4]| -> Result<_> {
        let (a, b) = (Input::new(l)?, Input::new(r)?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b))?;
        Ok((a, b, y))
    };
    check(
        "unet scores contiguous",
        contiguous([2, 8, 1024, 8], [2, 8, 8, 1024]),
        1,
        false,
        None,
    )?;
    check(
        "unet values contiguous",
        contiguous([2, 8, 1024, 7], [2, 8, 7, 8]),
        1,
        false,
        None,
    )?;
    let broadcast_scores = || -> Result<_> {
        let (a, b) = (Input::new([2, 1024, 8, 8])?, Input::new([1, 1024, 8, 8])?);
        let y = Tensor::input(&a)
            .swap_axes(1, 2)?
            .matmul(&Tensor::input(&b).move_axis(1, 3)?)?;
        Ok((a, b, y))
    };
    check("unet scores broadcast", broadcast_scores(), 1, false, None)?;
    let broadcast_values = || -> Result<_> {
        let (a, b) = (Input::new([2, 8, 1024, 7])?, Input::new([1, 7, 8, 8])?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b).swap_axes(1, 2)?)?;
        Ok((a, b, y))
    };
    check("unet values broadcast", broadcast_values(), 1, false, None)?;
    for (kind, scores) in [("scores", true), ("values", false)] {
        let case = |n, t, c| {
            if scores {
                vae_scores(n, t, c)
            } else {
                vae_values(n, t, c)
            }
        };
        check(
            &format!("vae {kind} dynamic"),
            case(dynamic(1), 4096, 64),
            1,
            false,
            None,
        )?;
        check(
            &format!("vae {kind} batch 2"),
            case(fixed(2), 4096, 64),
            1,
            false,
            None,
        )?;
        for t in [4095, 4097] {
            check(
                &format!("vae {kind} {t} tokens"),
                case(fixed(1), t, 64),
                1,
                false,
                None,
            )?;
        }
        for c in [63, 65] {
            check(
                &format!("vae {kind} {c} channels"),
                case(fixed(1), 4096, c),
                1,
                false,
                None,
            )?;
        }
    }
    let vae_scores_contiguous = || -> Result<_> {
        let (a, b) = (Input::new([1, 4096, 64])?, Input::new([1, 64, 4096])?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b))?;
        Ok((a, b, y))
    };
    check(
        "vae scores contiguous",
        vae_scores_contiguous(),
        1,
        false,
        None,
    )?;
    let vae_values_transposed = || -> Result<_> {
        let (a, b) = (Input::new([1, 4096, 4096])?, Input::new([1, 4096, 64])?);
        let y = Tensor::input(&a)
            .swap_axes(1, 2)?
            .matmul(&Tensor::input(&b))?;
        Ok((a, b, y))
    };
    check(
        "vae values transposed",
        vae_values_transposed(),
        1,
        false,
        None,
    )?;
    // The same sizes as cell 11's, with V the last of two batches.
    let vae_values_tail = || -> Result<_> {
        let (a, b) = (Input::new([1, 4096, 4096])?, Input::new([2, 4096, 64])?);
        let y = Tensor::input(&a).matmul(&Tensor::input(&b).tail(0, 1)?)?;
        Ok((a, b, y))
    };
    check("vae values tail", vae_values_tail(), 1, false, None)?;
    Ok(())
}

// Plain Metal: unset, conv2d takes its generated twin only for the fixed-batch specs in M2_CONV that won, and only on
// the 10-core base M2; a failed source or install there keeps stock and counts one fallback. TENSIL_M2_CONV=stock
// keeps stock; generated takes all 50 listed specs on any base M2 and fails preparation when it can't build them.
// cubecl generates every conv2d and fails preparation. Inputs carry 24-bit significands, so the sums round and the
// twin must still give the stock bits.
#[cfg(all(test, tensil_metal_test_hooks))]
#[test]
fn conv2d_default_takes_only_the_measured_specs() -> Result<()> {
    use crate::{Conv2d, Device, Dim, Input, Outputs, Tensor};
    #[cfg(tensil_cubecl)]
    if ran_in_isolation("metal::conv2d_default_takes_only_the_measured_specs") {
        return Ok(());
    }
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" {
        safe fn tensil_metal_test_m2_fail(fail: bool) -> bool;
    }
    // T1's conv grid: seed, batch, channels, height, width, outputs, kh, kw, stride, groups. Seeds 17, 25 and 26
    // were not raced; 27 came out neutral.
    const CELLS: [[usize; 10]; 53] = [
        [0, 2, 4, 6, 10, 32, 3, 3, 1, 1],
        [1, 2, 32, 6, 10, 32, 3, 3, 1, 1],
        [2, 2, 64, 6, 10, 64, 3, 3, 1, 1],
        [3, 2, 96, 6, 10, 32, 3, 3, 1, 1],
        [4, 2, 64, 6, 10, 32, 3, 3, 1, 1],
        [5, 2, 32, 6, 10, 4, 3, 3, 1, 1],
        [6, 2, 32, 6, 10, 32, 3, 3, 2, 1],
        [7, 2, 96, 6, 10, 32, 1, 1, 1, 1],
        [8, 2, 64, 6, 10, 32, 1, 1, 1, 1],
        [9, 2, 32, 3, 5, 64, 3, 3, 1, 1],
        [10, 2, 64, 3, 5, 64, 3, 3, 1, 1],
        [11, 2, 128, 3, 5, 64, 3, 3, 1, 1],
        [12, 2, 96, 3, 5, 64, 3, 3, 1, 1],
        [13, 2, 32, 3, 5, 64, 1, 1, 1, 1],
        [14, 2, 64, 3, 5, 64, 1, 1, 1, 1],
        [15, 2, 128, 3, 5, 64, 1, 1, 1, 1],
        [16, 2, 96, 3, 5, 64, 1, 1, 1, 1],
        [17, 1, 4, 6, 10, 4, 1, 1, 1, 1],
        [18, 1, 4, 6, 10, 64, 3, 3, 1, 1],
        [19, 1, 64, 6, 10, 64, 3, 3, 1, 1],
        [20, 1, 64, 12, 20, 64, 3, 3, 1, 1],
        [21, 1, 64, 12, 20, 32, 3, 3, 1, 1],
        [22, 1, 32, 12, 20, 32, 3, 3, 1, 1],
        [23, 1, 32, 12, 20, 3, 3, 3, 1, 1],
        [24, 1, 64, 12, 20, 32, 1, 1, 1, 1],
        [25, 1, 6, 1, 8, 6, 1, 4, 1, 6],
        [26, 1, 6, 1, 5, 6, 1, 4, 1, 6],
        [27, 1, 6, 1, 4, 6, 1, 4, 1, 6],
        [28, 2, 4, 64, 64, 32, 3, 3, 1, 1],
        [29, 2, 32, 64, 64, 32, 3, 3, 1, 1],
        [30, 2, 32, 64, 64, 32, 3, 3, 2, 1],
        [31, 2, 32, 32, 32, 64, 3, 3, 1, 1],
        [32, 2, 64, 32, 32, 64, 3, 3, 1, 1],
        [33, 2, 32, 32, 32, 64, 1, 1, 1, 1],
        [34, 2, 64, 32, 32, 64, 1, 1, 1, 1],
        [35, 2, 128, 32, 32, 64, 3, 3, 1, 1],
        [36, 2, 128, 32, 32, 64, 1, 1, 1, 1],
        [37, 2, 96, 32, 32, 64, 3, 3, 1, 1],
        [38, 2, 96, 32, 32, 64, 1, 1, 1, 1],
        [39, 2, 64, 64, 64, 64, 3, 3, 1, 1],
        [40, 2, 96, 64, 64, 32, 3, 3, 1, 1],
        [41, 2, 96, 64, 64, 32, 1, 1, 1, 1],
        [42, 2, 64, 64, 64, 32, 3, 3, 1, 1],
        [43, 2, 64, 64, 64, 32, 1, 1, 1, 1],
        [44, 2, 32, 64, 64, 4, 3, 3, 1, 1],
        [45, 1, 4, 64, 64, 4, 1, 1, 1, 1],
        [46, 1, 4, 64, 64, 64, 3, 3, 1, 1],
        [47, 1, 64, 64, 64, 64, 3, 3, 1, 1],
        [48, 1, 64, 128, 128, 64, 3, 3, 1, 1],
        [49, 1, 64, 128, 128, 32, 3, 3, 1, 1],
        [50, 1, 32, 128, 128, 32, 3, 3, 1, 1],
        [51, 1, 64, 128, 128, 32, 1, 1, 1, 1],
        [52, 1, 32, 128, 128, 3, 3, 3, 1, 1],
    ];
    fn sample(i: usize, seed: usize) -> f32 {
        let mut x = (i as u32) ^ (seed as u32 * 65537);
        x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
        x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
        (x >> 8) as f32 / 8388608. - 1.
    }
    // Prepares and runs one cell as the base M2 with `cores`, or off it with None, under `mode`. Returns the conv2d
    // dispatch counts, the fallbacks counted while preparing, and the bits.
    let run = |[seed, n, c, h, w, o, kh, kw, s, g]: [usize; 10],
               batch: Option<usize>,
               dynamic: bool,
               cores: Option<u32>,
               mode: Option<bool>|
     -> Result<(String, usize, Vec<u32>)> {
        let n = batch.unwrap_or(n);
        let pad = if g == 1 { kh / 2 } else { 0 };
        let dim = if dynamic {
            Dim::dynamic(1..=n + 1)?
        } else {
            n.into()
        };
        let x = Input::new((dim, c, h, w))?;
        let wt = Input::new([o, c / g, kh, kw])?;
        let params = Conv2d {
            stride: [s; 2],
            padding: [[pad; 2]; 2],
            dilation: [1; 2],
            groups: g,
        };
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).conv2d(&Tensor::input(&wt), params)?);
        let device = Device::Metal;
        let mut ws = device.workspace()?;
        // Fallback counts outlive a route reset, so take the difference.
        let fallbacks = || {
            let route = bf16_route(true);
            let (_, map) = route.split_once("\"implementation_fallbacks\":{").unwrap();
            let count = map
                .split_once('}')
                .unwrap()
                .0
                .split(',')
                .find_map(|e| e.strip_prefix("\"conv2d\":"));
            count.map_or(0usize, |n| n.parse().unwrap())
        };
        let before = fallbacks();
        M2_DEFAULTS.set(Some(cores.is_some()));
        M2_CORES.set(cores);
        CONV_MODE.set(Some(mode));
        let plan = outputs.prepare(&mut ws);
        CONV_MODE.set(None);
        set_m2(None);
        let plan = plan?;
        let fallbacks = fallbacks() - before;
        let mut xb = x.reserve(device)?;
        xb.fill([n, c, h, w], |i| sample(i, 2 * seed + 1))?;
        let mut wb = wt.reserve(device)?;
        wb.fill([o, c / g, kh, kw], |i| sample(i, 2 * seed + 2))?;
        let mut yb = y.reserve(device)?;
        plan.run(&mut ws, [x.bind(&xb), wt.bind(&wb)], [y.bind(&mut yb)])?;
        let route = bf16_route(true);
        let key = "\"kernel:conv2d\":[";
        let at = route.find(key).expect(&route) + key.len();
        let counts = route[at..at + route[at..].find(']').unwrap()].to_string();
        Ok((
            counts,
            fallbacks,
            yb.read()?.iter().map(|v| v.to_bits()).collect(),
        ))
    };
    let stock = |bits: &Vec<u32>| ("1,0".to_string(), 0, bits.clone());
    for cell in CELLS {
        let seed = cell[0];
        let raced = ![17, 25, 26].contains(&seed);
        let won = raced && seed != 27;
        if cfg!(tensil_cubecl) {
            for mode in [None, Some(false), Some(true)] {
                assert_eq!(
                    run(cell, None, false, Some(8), mode)?.0,
                    "0,1",
                    "seed {seed}"
                );
            }
            assert!(!tensil_metal_test_m2_fail(true));
            assert!(
                run(cell, None, false, Some(10), None).is_err(),
                "seed {seed}"
            );
            assert!(!tensil_metal_test_m2_fail(false));
            continue;
        }
        let bits = run(cell, None, false, None, None)?.2;
        let generated = ("0,1".to_string(), 0, bits.clone());
        assert_eq!(
            run(cell, None, false, Some(10), None)?,
            if won { generated.clone() } else { stock(&bits) },
            "seed {seed}"
        );
        assert_eq!(
            run(cell, None, false, Some(10), Some(false))?,
            stock(&bits),
            "seed {seed} stock"
        );
        for cores in [10, 8] {
            let explicit = run(cell, None, false, Some(cores), Some(true))?;
            assert_eq!(
                explicit,
                if raced {
                    generated.clone()
                } else {
                    stock(&bits)
                },
                "seed {seed} generated {cores}"
            );
        }
        assert_eq!(
            run(cell, None, false, None, Some(true))?,
            stock(&bits),
            "seed {seed} generated off M2"
        );
        for cores in [8, 0, 12] {
            assert_eq!(
                run(cell, None, false, Some(cores), None)?,
                stock(&bits),
                "seed {seed} {cores} cores"
            );
        }
        // Plans that cannot take the twin never lower it, so a forced source failure stays unused.
        let mut cases = vec![
            (None, true, Some(10), bits.clone()),
            (None, false, Some(8), bits.clone()),
        ];
        for b in [cell[1] - 1, cell[1] + 1] {
            // Seeds 2 and 19, and 39 and 47, are one spec at two batches, so each is the other's neighbour.
            if b > 0 && !CELLS.iter().any(|o| o[1] == b && o[2..] == cell[2..]) {
                cases.push((
                    Some(b),
                    false,
                    Some(10),
                    run(cell, Some(b), false, None, None)?.2,
                ));
            }
        }
        for (batch, dynamic, cores, bits) in cases {
            FAIL_SOURCE.set(Some(c"conv2d"));
            let got = run(cell, batch, dynamic, cores, None)?;
            assert_eq!(
                FAIL_SOURCE.replace(None),
                Some(c"conv2d"),
                "seed {seed} batch {batch:?} dynamic {dynamic}"
            );
            assert_eq!(
                got,
                stock(&bits),
                "seed {seed} batch {batch:?} dynamic {dynamic}"
            );
        }
        if won {
            FAIL_SOURCE.set(Some(c"conv2d"));
            let got = run(cell, None, false, Some(10), None)?;
            assert!(FAIL_SOURCE.get().is_none());
            assert_eq!(got, ("1,0".into(), 1, bits.clone()), "seed {seed} source");
            assert!(!tensil_metal_test_m2_fail(true));
            let got = run(cell, None, false, Some(10), None)?;
            assert!(
                !tensil_metal_test_m2_fail(false),
                "seed {seed} install hook unused"
            );
            assert_eq!(got, ("1,0".into(), 1, bits.clone()), "seed {seed} install");
            assert_eq!(
                run(cell, None, false, Some(10), None)?,
                generated,
                "seed {seed} after"
            );
        }
        if raced {
            assert!(!tensil_metal_test_m2_fail(true));
            assert!(
                run(cell, None, false, Some(10), Some(true)).is_err(),
                "seed {seed} explicit install"
            );
            assert!(!tensil_metal_test_m2_fail(false));
            bf16_route(true);
        }
    }
    Ok(())
}

// The stock kernel needs Apple7, so on a GPU without it this compares the generic route with
// itself; run it with TENSIL_METAL_ROUTE=m1 there.
#[cfg(all(test, tensil_cubecl))]
#[test]
fn generated_one_row_dense_matches_the_stock_kernel() -> Result<()> {
    unsafe extern "C" {
        fn tensil_metal_m1_max() -> bool;
    }
    let apple7 = tensil_metal_apple7();
    let m1_max = unsafe { tensil_metal_m1_max() };
    let mut ws = Workspace::new()?;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // 4128 inputs give 1032 float4 groups, so the 32 lanes run different trip counts. 1028 outputs
    // are outside the singleDown gate, and the capability, M5 Max and M1 Max routes run gemv at
    // 8960->1536.
    for (inputs, outputs) in [(8960, 1536), (4096, 1024), (4128, 1024), (4096, 1028)] {
        let gemv = (inputs, outputs) == (8960, 1536)
            && (tensil_metal_capability() || tensil_metal_m5_max() || m1_max);
        let want_single = apple7 && outputs % 64 == 0 && !gemv;
        let special = [0x8000u16, 0x0001, 0x807f, 0x7f80, 0xff80, 0x7fc0, 0x0080];
        let data = (0..outputs * inputs)
            .map(|i| match i / inputs {
                col if col < special.len() && i % 97 == 0 => special[col],
                _ => (0x3c00 + (next() % 0x0400) as u16) | (next() as u16 & 0x8000),
            })
            .collect();
        let layer = Linear::dense_bf16([outputs, inputs], data)?;
        let mut x = Buffer::new(inputs)?;
        for (i, v) in x.as_mut_slice().iter_mut().enumerate() {
            *v = match i % 101 {
                0 => -0.,
                1 => f32::from_bits(0x0000_0007),
                _ => ((next() % 2001) as f32 - 1000.) / 997.,
            };
        }
        let mut results = Vec::new();
        for generated in [false, true] {
            let mut plan = Plan::raw_stage(&layer, &(1..=1), generated, false)?;
            let single = unsafe { tensil_metal_runs_single_down(plan.handle.as_ptr()) };
            assert_eq!(single, want_single, "{inputs}->{outputs} route");
            if generated {
                use std::io::Write;
                let line =
                    format!("{inputs}->{outputs} one-row dense: runs_single_down={single}\n");
                std::io::stderr().write_all(line.as_bytes()).unwrap();
            }
            let mut out = Buffer::new(outputs)?;
            plan.run(&mut ws, &x, None, &mut out, 1)?;
            results.push(out.as_slice().to_vec());
        }
        let differ = results[0]
            .iter()
            .zip(&results[1])
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(differ, None, "{inputs}->{outputs} bits");
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn generated_one_row_mx_matches_the_stock_kernel() -> Result<()> {
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" {
        fn tensil_metal_mx_route(plan: *const c_void, cols: *mut u32) -> bool;
    }
    let mut ws = Workspace::new()?;
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for outputs in [5760, 2880] {
        let codes = (0..outputs * 2880 / 2).map(|_| next() as u8).collect();
        let scales = (0..outputs * 90)
            .map(|_| 120 + (next() % 10) as u8)
            .collect();
        let layer = Linear::from(crate::MxFp4::from_parts([outputs, 2880], codes, scales)?);
        let mut x = Buffer::new(2880)?;
        for v in x.as_mut_slice() {
            *v = ((next() % 2001) as f32 - 1000.) / 997.;
        }
        let mut results = Vec::new();
        for (generated, fail) in [(false, false), (true, false), (true, true)] {
            let prepare = || Plan::raw_stage(&layer, &(1..=1), generated, false);
            let mut plan = if fail {
                if cfg!(tensil_cubecl) || !tensil_metal_apple7() {
                    continue;
                }
                fail_source(c"project_mx_vec", prepare)?
            } else {
                prepare()?
            };
            let mut cols = 0;
            let installed = unsafe { tensil_metal_mx_route(plan.handle.as_ptr(), &mut cols) };
            // The generated shader replaces the stock one-row kernel, which needs Apple7.
            assert_eq!(
                installed,
                generated
                    && !fail
                    && (generated_by_default(cols) || cfg!(tensil_cubecl) && cols != 0)
            );
            if generated && !fail {
                // Passing tests capture print!, and a receipt has to show which kernel ran.
                use std::io::Write;
                let line =
                    format!("{outputs}x2880 one-row MXFP4: generated={installed} cols={cols}\n");
                std::io::stderr().write_all(line.as_bytes()).unwrap();
            }
            let mut out = Buffer::new(outputs)?;
            plan.run(&mut ws, &x, None, &mut out, 1)?;
            results.push(out.as_slice().to_vec());
        }
        for result in &results[1..] {
            assert!(results[0]
                .iter()
                .zip(result)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
    Ok(())
}

// An explicit M5 opt-in under TENSIL_METAL_ROUTE=m5max must run its kernel at each site it applies to, or fail to
// prepare with Error::Unsupported naming the switch; a plan with no such site must prepare as before. The
// switches are read once per process, so each case reruns this binary with its own, and, in builds with
// TENSIL_METAL_TEST_HOOKS=1, with tensil_metal_test_m5_fail's bits in M5_OPTIN.
#[cfg(test)]
mod m5_optins {
    use crate::{Device, Dim, Error, Input, Linear, Outputs, Result, Tensor};

    #[cfg(tensil_metal_test_hooks)]
    unsafe extern "C" {
        fn tensil_metal_test_m5_fail(bits: u32);
    }

    const CHILD: &str = "M5_OPTIN";
    const FP16X2: (&str, &str) = ("TENSIL_M5_PREFILL_GEMM", "fp16x2");
    const LIMBS: (&str, &str) = ("TENSIL_M5_P512_SWIGLU", "1");

    // In the parent, reruns `name` once per fail bitmask and returns None; in the child, sets its bits and
    // returns the switch it runs under.
    fn child(name: &str, switch: (&str, &str), fails: &[u32]) -> Option<String> {
        if let Ok(_bits) = std::env::var(CHILD) {
            #[cfg(tensil_metal_test_hooks)]
            unsafe {
                tensil_metal_test_m5_fail(_bits.parse().unwrap())
            };
            return Some(format!("{}={}", switch.0, switch.1));
        }
        for bits in fails {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    &format!("metal::m5_optins::{name}"),
                    "--exact",
                    "--nocapture",
                ])
                .env(CHILD, bits.to_string())
                .env("TENSIL_METAL_ROUTE", "m5max")
                .env(switch.0, switch.1)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "fail bits {bits}: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        None
    }

    fn w(rows: usize, cols: usize, salt: usize) -> Result<Linear> {
        let bits = (0..rows * cols)
            .map(|i| (((((i ^ salt) * 2654435761) % 4093) as f32 / 2048. - 1.) / 64.).to_bits())
            .map(|b| (b >> 16) as u16)
            .collect();
        Linear::dense_bf16([rows, cols], bits)
    }

    // Prepares `y` of `x`, binds `rows` rows of `width` values, and runs it; Ok(None) when the plan is unsupported under
    // `switch`, else the route's count of each of `kernels`.
    fn run(
        x: &Input<2>,
        y: &Tensor<2>,
        [rows, width]: [usize; 2],
        switch: &str,
        kernels: &[&str],
    ) -> Result<Option<Vec<usize>>> {
        let device = Device::Metal;
        let mut ws = device.workspace()?;
        let mut outputs = Outputs::new();
        let out = outputs.request(y);
        let plan = match outputs.prepare(&mut ws) {
            Err(Error::Unsupported(message)) if message.starts_with(switch) => return Ok(None),
            plan => plan?,
        };
        let (mut xb, mut yb) = (x.reserve(device)?, out.reserve(device)?);
        xb.fill([rows, width], |i| (i % 61) as f32 / 30. - 1.)?;
        device.bf16_route(true);
        plan.run(&mut ws, [x.bind(&xb)], [out.bind(&mut yb)])?;
        let route = device.bf16_route(true).unwrap();
        Ok(Some(
            kernels
                .iter()
                .map(|name| {
                    let at = route.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
                    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
                    route[at..at + digits].parse().unwrap()
                })
                .collect(),
        ))
    }

    // A Qwen2.5-1.5B MLP with its residual, so both the gate/up and the down sites exist.
    fn mlp(switch: &str, kernels: &[&str]) -> Result<Option<Vec<usize>>> {
        let (k, n) = (1536, 8960);
        let x = Input::new((Dim::dynamic(1..=512)?, k))?;
        let xt = Tensor::input(&x);
        let h = (&xt.project(&w(n, k, 3)?)?.silu() * &xt.project(&w(n, k, 4)?)?)?;
        run(
            &x,
            &(&h.project(&w(k, n, 5)?)? + &xt)?,
            [512, k],
            switch,
            kernels,
        )
    }

    #[test]
    fn fp16x2_runs_or_is_unsupported() -> Result<()> {
        let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(switch) = child("fp16x2_runs_or_is_unsupported", FP16X2, &[0]) else {
            return Ok(());
        };
        if let Some(counts) = mlp(&switch, &["fp16x2_swiglu", "fp16x2_down"])? {
            assert!(counts.iter().all(|&c| c > 0), "{switch}: {counts:?}");
        }
        Ok(())
    }

    #[cfg(tensil_metal_test_hooks)]
    #[test]
    fn fp16x2_sites_are_unsupported_without_pipelines() -> Result<()> {
        let Some(switch) = child(
            "fp16x2_sites_are_unsupported_without_pipelines",
            FP16X2,
            &[1],
        ) else {
            return Ok(());
        };
        assert!(mlp(&switch, &[])?.is_none(), "the MLP prepared");
        let x = Input::new((32, 8960))?;
        let down = Tensor::input(&x).project(&w(1536, 8960, 5)?)?;
        assert!(
            run(&x, &down, [32, 8960], &switch, &[])?.is_none(),
            "a 32-row down projection prepared"
        );
        // A fixed 31-row chunk appended to a 1..=32 prefix reaches 32 rows after one filled row.
        let x = Input::new((31, 8960))?;
        let mut ws = Device::Metal.workspace()?;
        let mut outputs = Outputs::new();
        let (all, _cache) = Tensor::input(&x).append_rows(Dim::dynamic(1..=32)?, &mut outputs)?;
        let _y = outputs.request(&all.project(&w(1536, 8960, 5)?)?);
        assert!(
            matches!(outputs.prepare(&mut ws), Err(Error::Unsupported(m)) if m.starts_with(&switch)),
            "an append reaching 32 rows prepared"
        );
        // With 32 keys the same mask admits 32 queries.
        let x = Input::new((Dim::dynamic(1..=32)?, 32))?;
        let scores = Tensor::input(&x)
            .mask_causal()?
            .softmax(1)?
            .pad(1, 0, 8928)?;
        let mut outputs = Outputs::new();
        let _y = outputs.request(&scores.project(&w(1536, 8960, 5)?)?);
        assert!(
            matches!(outputs.prepare(&mut ws), Err(Error::Unsupported(m)) if m.starts_with(&switch)),
            "a 32-query mask prepared"
        );
        Ok(())
    }

    #[cfg(tensil_metal_test_hooks)]
    #[test]
    fn fp16x2_non_sites_prepare_without_pipelines() -> Result<()> {
        let Some(switch) = child("fp16x2_non_sites_prepare_without_pipelines", FP16X2, &[1]) else {
            return Ok(());
        };
        let x = Input::new((64, 8960))?;
        let r = Input::new((64, 1536))?;
        let down = (&Tensor::input(&x).project(&w(1536, 8960, 5)?)? + &Tensor::input(&r))?;
        let mut ws = Device::Metal.workspace()?;
        let mut outputs = Outputs::new();
        let _y = outputs.request(&down);
        outputs.prepare(&mut ws)?;
        // 3 x 10 or 3 x 11 rows: between 32 and 512 by bounds, but never either.
        let x = Input::new((3, Dim::dynamic(10..=11)?, 8960))?;
        let down = Tensor::input(&x).project(&w(1536, 8960, 5)?)?;
        let mut outputs = Outputs::new();
        let _y = outputs.request(&down);
        outputs.prepare(&mut ws)?;
        // A fixed 33-row chunk appended to a 1..=33 prefix: the prefix only ever holds 33 rows.
        let x = Input::new((33, 8960))?;
        let mut outputs = Outputs::new();
        let (all, _cache) = Tensor::input(&x).append_rows(Dim::dynamic(1..=33)?, &mut outputs)?;
        let _y = outputs.request(&all.project(&w(1536, 8960, 5)?)?);
        outputs.prepare(&mut ws)?;
        // Appending a 1..=32-row chunk to a fixed 16-row prefix keeps the chunk to 16 rows.
        let x = Input::new((Dim::dynamic(1..=32)?, 8960))?;
        let mut outputs = Outputs::new();
        let (_all, _cache) = Tensor::input(&x).append_rows(Dim::from(16), &mut outputs)?;
        let _y = outputs.request(&Tensor::input(&x).project(&w(1536, 8960, 5)?)?);
        outputs.prepare(&mut ws)?;
        // The same through a 1..=64-row prefix whose own length is a chunk appended to a fixed 16-row prefix.
        let prefix = Dim::dynamic(1..=64)?;
        let z = Input::new((prefix, 8960))?;
        let mut outputs = Outputs::new();
        let (_all, _cache) = Tensor::input(&x).append_rows(prefix, &mut outputs)?;
        let (_all, _cache) = Tensor::input(&z).append_rows(Dim::from(16), &mut outputs)?;
        let _y = outputs.request(&Tensor::input(&x).project(&w(1536, 8960, 5)?)?);
        outputs.prepare(&mut ws)?;
        // A causal or window mask over 16 keys keeps its 1..=32 queries to 16.
        let x = Input::new((Dim::dynamic(1..=32)?, 16))?;
        for masked in [
            Tensor::input(&x).mask_causal()?,
            Tensor::input(&x).mask_window(4)?,
        ] {
            let scores = masked.softmax(1)?.pad(1, 0, 8944)?;
            let mut outputs = Outputs::new();
            let _y = outputs.request(&scores.project(&w(1536, 8960, 5)?)?);
            outputs.prepare(&mut ws)?;
        }
        let x = Input::new((512, 1536))?;
        let gate = Tensor::input(&x).project(&w(8960, 1536, 3)?)?;
        assert!(
            run(&x, &gate, [512, 1536], &switch, &[])?.is_some(),
            "a lone gate projection was unsupported"
        );
        super::Plan::raw_stage(&w(1536, 8960, 5)?, &(1..=512), false, false)?;
        Ok(())
    }

    #[test]
    fn limbs_run_or_are_unsupported() -> Result<()> {
        let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(switch) = child("limbs_run_or_are_unsupported", LIMBS, &[0]) else {
            return Ok(());
        };
        if let Some(counts) = mlp(&switch, &["p512_swiglu_limbs"])? {
            assert!(counts[0] > 0, "{switch}: {counts:?}");
        }
        Ok(())
    }

    #[cfg(tensil_metal_test_hooks)]
    #[test]
    fn limbs_are_unsupported_without_pipelines() -> Result<()> {
        let Some(switch) = child("limbs_are_unsupported_without_pipelines", LIMBS, &[1, 2]) else {
            return Ok(());
        };
        assert!(mlp(&switch, &[])?.is_none(), "the MLP prepared");
        Ok(())
    }

    #[cfg(tensil_metal_test_hooks)]
    #[test]
    fn limbs_non_sites_prepare_without_pipelines() -> Result<()> {
        if child("limbs_non_sites_prepare_without_pipelines", LIMBS, &[1, 2]).is_none() {
            return Ok(());
        }
        // 1..=512 rows by bounds, but appended to a fixed one-row prefix, so only ever one.
        let (k, n) = (1536, 8960);
        let x = Input::new((Dim::dynamic(1..=512)?, k))?;
        let xt = Tensor::input(&x);
        let mut outputs = Outputs::new();
        let (_all, _cache) = xt.append_rows(Dim::from(1), &mut outputs)?;
        let h = (&xt.project(&w(n, k, 3)?)?.silu() * &xt.project(&w(n, k, 4)?)?)?;
        let _y = outputs.request(&(&h.project(&w(k, n, 5)?)? + &xt)?);
        outputs.prepare(&mut Device::Metal.workspace()?)?;
        Ok(())
    }
}

// Projections with BF16 weights and FP32 rows on the M5 route, in children on TENSIL_METAL_ROUTE=m5max, which sets the
// backend's own M5 Max check. On the 40-core M5 Max the default runs the generated tile only for 1536 -> 1536 at 512
// rows, with only project_tile:840 moved to generated, and gives the bits of the stock tile that TENSIL_M5_TILE=stock,
// a failed install, the 32-core part and other GPUs keep; only the failed install counts a fallback. Other shapes,
// including 256 -> 256, which also tiles with 0x840 at 512 rows, other row counts, and a joined gate and up plan, which
// takes slot 14 at one row under TENSIL_DECODE_GEMV=tile, run what stock runs. Any other value fails on every GPU.
// The base M2's own defaults are off throughout.
#[cfg(all(test, not(tensil_cubecl)))]
#[test]
fn m5_tile_matches_stock_at_its_rows() -> Result<()> {
    use crate::{Device, Dim, Input, Linear, Outputs, Tensor};
    const CASE: &str = "TENSIL_TEST_M5_TILE";
    let Ok(case) = std::env::var(CASE) else {
        for case in ["shapes", "joined"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["metal::m5_tile_matches_stock_at_its_rows", "--exact"])
                .env(CASE, case)
                .env("TENSIL_METAL_ROUTE", "m5max")
                .env_remove("TENSIL_M5_TILE")
                .env_remove("TENSIL_DECODE_GEMV");
            if case == "joined" {
                child.env("TENSIL_DECODE_GEMV", "tile");
            }
            let out = child.output().unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{case}: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return Ok(());
    };
    let joined = case == "joined";
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::Metal;
    let map = |route: &str, key: &str| {
        let (_, m) = route.split_once(&format!("\"{key}\":")).unwrap();
        m[..=m.find('}').unwrap()].to_string()
    };
    let sample = |i: usize| ((i * 2654435761 % 4093) as f32 - 2046.) / 1536.;
    let bf16 = |width: usize, inputs: usize, seed: usize| {
        let weights =
            (0..width * inputs).map(|i| ((sample(i * 3 + seed) / 16.).to_bits() >> 16) as u16);
        Linear::dense_bf16([width, inputs], weights.collect())
    };
    let (stock_tile, generated_tile) = (
        "\"kernel:project_tile:840\":[1,0]",
        "\"kernel:project_tile:840\":[0,1]",
    );
    // Prepares `y` once per arm and runs each at `rows`; returns each arm's implementations and bits per row count.
    // A failed install counts a fallback only where `tiled` says the plan tries one.
    type Arm = (Option<bool>, (bool, u32), bool);
    type Run = (String, Vec<u32>);
    let runs = |x: &Input<2>,
                inputs: usize,
                tiled: bool,
                y: &Tensor<2>,
                arms: &[Arm],
                rows: &[usize]|
     -> Result<Vec<Vec<Run>>> {
        let mut plans = Vec::new();
        for &(setting, gpu, fail) in arms {
            let mut ws = device.workspace()?;
            let mut outputs = Outputs::new();
            let y = outputs.request(y);
            let before = map(&bf16_route(false), "implementation_fallbacks");
            set_m2(Some(false));
            M5_TILE.set(Some(setting));
            M5_TILE_GPU.set(Some(gpu));
            KH_INSTALL_FAIL.set(fail);
            let plan = outputs.prepare(&mut ws);
            KH_INSTALL_FAIL.set(false);
            M5_TILE.set(None);
            M5_TILE_GPU.set(None);
            set_m2(None);
            let after = map(&bf16_route(false), "implementation_fallbacks");
            assert_eq!(
                after != before,
                fail && tiled,
                "{setting:?} {gpu:?} {fail}: {after}"
            );
            plans.push((plan?, ws, y));
        }
        let mut xb = x.reserve(device)?;
        let mut out = Vec::new();
        for &n in rows {
            xb.fill([n, inputs], |i| sample(i * 7 + n))?;
            let mut at = Vec::new();
            for (plan, ws, y) in &mut plans {
                let mut yb = y.reserve(device)?;
                bf16_route(true);
                plan.run(ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let bits: Vec<_> = yb.read()?.iter().map(|v| v.to_bits()).collect();
                at.push((map(&bf16_route(true), "implementations"), bits));
            }
            out.push(at);
        }
        Ok(out)
    };
    let x = Input::new((Dim::dynamic(1..=513)?, 1536))?;
    if joined {
        let input = Tensor::input(&x);
        let (gate, up) = (bf16(8960, 1536, 5)?, bf16(8960, 1536, 11)?);
        let y = (&input.project(&gate)?.silu() * &input.project(&up)?)?;
        let rows = [1, 32, 512];
        let arms = [(None, (true, 40), false), (Some(true), (true, 40), false)];
        for (n, at) in rows.iter().zip(runs(&x, 1536, false, &y, &arms, &rows)?) {
            assert!(
                at[0] == at[1],
                "joined at {n} rows: {} and {}",
                at[0].0,
                at[1].0
            );
            if *n == 1 {
                assert!(at[0].0.contains(stock_tile), "joined at 1 row: {}", at[0].0);
            }
        }
        return Ok(());
    }
    let arms = [
        (None, (true, 40), false),
        (None, (true, 40), true),
        (Some(true), (true, 40), false),
        (None, (true, 32), false),
        (None, (false, 40), false),
    ];
    let rows = [1, 31, 32, 33, 511, 512, 513];
    let mut switched = Vec::new();
    for (inputs, width) in [
        (1536, 1536),
        (1536, 256),
        (8960, 1536),
        (1536, 8960),
        (256, 256),
    ] {
        let x = Input::new((Dim::dynamic(1..=513)?, inputs))?;
        let y = Tensor::input(&x).project(&bf16(width, inputs, width)?)?;
        for (n, at) in rows.iter().zip(runs(
            &x,
            inputs,
            (inputs, width) == (1536, 1536),
            &y,
            &arms,
            &rows,
        )?) {
            let what = format!("{inputs} -> {width} at {n} rows");
            for run in &at[1..] {
                assert!(run.1 == at[0].1, "{what}: bits");
                assert_eq!(run.0, at[2].0, "{what}");
            }
            if *n == 512 && (inputs, width) == (256, 256) {
                assert!(at[2].0.contains(stock_tile), "{what}: control");
            }
            let mut want = at[2].0.clone();
            if *n == 512 && (inputs, width) == (1536, 1536) && want.contains(stock_tile) {
                want = want.replace(stock_tile, generated_tile);
                switched.push((inputs, width));
            }
            assert_eq!(at[0].0, want, "{what}");
        }
    }
    assert_eq!(
        switched,
        [(1536, 1536)],
        "run with TENSIL_METAL_ROUTE=m5max"
    );
    for gpu in [(true, 40), (false, 10)] {
        let mut outputs = Outputs::new();
        let _y = outputs.request(&Tensor::input(&x).project(&bf16(256, 1536, 3)?)?);
        let mut ws = device.workspace()?;
        M5_TILE.set(Some(Some(false)));
        M5_TILE_GPU.set(Some(gpu));
        let plan = outputs.prepare(&mut ws);
        M5_TILE.set(None);
        M5_TILE_GPU.set(None);
        assert_eq!(
            plan.err(),
            Some(Error::Unsupported("TENSIL_M5_TILE: expected stock")),
            "{gpu:?}"
        );
    }
    Ok(())
}

// Each case needs a cold pipeline cache and its own environment.
#[cfg(all(test, not(tensil_cubecl)))]
#[test]
fn m5_residual_add_matches_stock_at_its_rows() -> Result<()> {
    use crate::{Device, Dim, Input, Outputs, Tensor};
    const CASE: &str = "M5_RESIDUAL_ADD_CASE";
    let Ok(case) = std::env::var(CASE) else {
        for case in ["generated", "fallback", "stock", "bogus", "smaller"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.env_remove("TENSIL_M5_RESIDUAL_ADD");
            child.env("TENSIL_M5_POINTWISE", "stock");
            if matches!(case, "stock" | "bogus") {
                child.env("TENSIL_M5_RESIDUAL_ADD", case);
            }
            let out = child
                .args([
                    "metal::m5_residual_add_matches_stock_at_its_rows",
                    "--exact",
                    "--nocapture",
                ])
                .env(CASE, case)
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{case}: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return Ok(());
    };
    set_m2(Some(false));
    let device = Device::Metal;
    // The stock and generated broadcast_add runs since the last reset, and the cumulative broadcast_add fallbacks.
    let bound = || -> [usize; 2] {
        let route = bf16_route(true);
        let Some(at) = route.find("\"kernel:broadcast_add\":[") else {
            return [0, 0];
        };
        let rest = &route[at + 24..];
        let pair: Vec<usize> = rest[..rest.find(']').unwrap()]
            .split(',')
            .map(|n| n.parse().unwrap())
            .collect();
        [pair[0], pair[1]]
    };
    let fallbacks = || -> usize {
        let route = bf16_route(false);
        let (_, map) = route.split_once("\"implementation_fallbacks\":{").unwrap();
        let (map, _) = map.split_once('}').unwrap();
        map.split(',')
            .find_map(|e| e.strip_prefix("\"broadcast_add\":"))
            .map_or(0, |n| n.parse().unwrap())
    };
    // Varied finite values, then signed zeros, subnormals, infinities and NaN payloads at fixed offsets.
    let value = |i: usize, salt: u32| -> f32 {
        const SPECIAL: [u32; 12] = [
            0x00000000, 0x80000000, 0x00000001, 0x807fffff, 0x00400000, 0x7f800000, 0xff800000,
            0x7fc00000, 0x7fc0abcd, 0xffc00001, 0x7f7fffff, 0x00800000,
        ];
        let x = (i as u32 ^ salt).wrapping_mul(2654435761);
        if i % 97 < 12 {
            f32::from_bits(SPECIAL[(i % 97 + salt as usize) % 12])
        } else {
            f32::from_bits((x & 0x807fffff) | (((x >> 23) % 60 + 97) << 23))
        }
    };
    let run = |width: usize,
               mul: bool,
               on: bool,
               fail: bool,
               rows: &[usize]|
     -> Result<Vec<(Vec<u32>, [usize; 2])>> {
        let dim = Dim::dynamic(1..=513)?;
        let (x, r) = (Input::new((dim, width))?, Input::new((dim, width))?);
        let (xt, rt) = (Tensor::input(&x), Tensor::input(&r));
        let mut outputs = Outputs::new();
        let y = outputs.request(&if mul { (&xt * &rt)? } else { (&xt + &rt)? });
        let mut ws = device.workspace()?;
        M5_RESIDUAL_ADD.set(Some((on, if case == "smaller" { 32 } else { 40 })));
        let plan = if fail {
            fail_source(c"broadcast_add", || outputs.prepare(&mut ws))
        } else {
            outputs.prepare(&mut ws)
        };
        M5_RESIDUAL_ADD.set(None);
        let plan = plan?;
        let mut out = Vec::new();
        for &n in rows {
            let (mut xb, mut rb, mut yb) =
                (x.reserve(device)?, r.reserve(device)?, y.reserve(device)?);
            xb.fill([n, width], |i| value(i, 0))?;
            rb.fill([n, width], |i| value(i, 5))?;
            bound();
            plan.run(&mut ws, [x.bind(&xb), r.bind(&rb)], [y.bind(&mut yb)])?;
            out.push((yb.read()?.iter().map(|v| v.to_bits()).collect(), bound()));
        }
        Ok(out)
    };
    let rows = [1, 2, 32, 31, 33, 512, 511, 513, 32];
    if matches!(case.as_str(), "bogus" | "fallback") {
        for dim in [
            Dim::from(1),
            Dim::from(31),
            Dim::from(512),
            Dim::dynamic(33..=513)?,
        ] {
            let x = Input::new((dim, 1536))?;
            let r = Input::new((dim, 1536))?;
            let mut outputs = Outputs::new();
            let _y = outputs.request(&(&Tensor::input(&x) + &Tensor::input(&r))?);
            let mut ws = device.workspace()?;
            M5_RESIDUAL_ADD.set(Some((true, 40)));
            FAIL_SOURCE.set(Some(c"broadcast_add"));
            let _plan = outputs.prepare(&mut ws)?;
            M5_RESIDUAL_ADD.set(None);
            assert_eq!(FAIL_SOURCE.take(), Some(c"broadcast_add"));
            assert_eq!(fallbacks(), 0);
        }
    }
    if case == "bogus" {
        assert_eq!(
            run(1536, false, true, false, &rows).err(),
            Some(Error::Unsupported("TENSIL_M5_RESIDUAL_ADD: expected stock"))
        );
        return Ok(());
    }
    let stock = run(1536, false, false, false, &rows)?;
    for (n, (_, b)) in rows.iter().zip(&stock) {
        assert_eq!(*b, [0, 0], "opt-out at {n} rows");
    }
    let same = |arm: &[(Vec<u32>, [usize; 2])], generated: &[usize]| {
        for ((n, (s, _)), (g, b)) in rows.iter().zip(&stock).zip(arm) {
            assert!(s == g, "{case} at {n} rows: bits differ from stock");
            assert_eq!(
                *b,
                [0, usize::from(generated.contains(n))],
                "{case} at {n} rows"
            );
        }
    };
    if matches!(case.as_str(), "stock" | "smaller") {
        same(&run(1536, false, true, false, &rows)?, &[]);
        assert_eq!(fallbacks(), 0);
    } else if case == "generated" {
        same(&run(1536, false, true, false, &rows)?, &[32]);
        let dim = Dim::dynamic(1..=32)?;
        let x = Input::new((2, dim, 1536))?;
        let r = Input::new((2, dim, 1536))?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&(&Tensor::input(&x) + &Tensor::input(&r))?);
        let mut ws = device.workspace()?;
        M5_RESIDUAL_ADD.set(Some((true, 40)));
        let plan = outputs.prepare(&mut ws)?;
        M5_RESIDUAL_ADD.set(None);
        let (mut xb, mut rb, mut yb) = (x.reserve(device)?, r.reserve(device)?, y.reserve(device)?);
        for n in [16, 32] {
            xb.fill([2, n, 1536], |i| value(i, 0))?;
            rb.fill([2, n, 1536], |i| value(i, 5))?;
            bound();
            plan.run(&mut ws, [x.bind(&xb), r.bind(&rb)], [y.bind(&mut yb)])?;
            assert_eq!(bound(), [0, usize::from(n == 16)]);
            if n == 16 {
                let flat = rows.iter().position(|&n| n == 32).unwrap();
                assert!(yb
                    .read()?
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(stock[flat].0.iter().copied()));
            }
        }
        // A source failure armed now would only show if a later prepare lowered again.
        FAIL_SOURCE.set(Some(c"broadcast_add"));
        same(&run(1536, false, true, false, &rows)?, &[32]);
        assert_eq!(
            FAIL_SOURCE.take(),
            Some(c"broadcast_add"),
            "a later prepare lowered again"
        );
        for (width, mul) in [(256, false), (8960, false), (1536, true)] {
            for (_, b) in run(width, mul, true, false, &[1, 32, 512])? {
                assert_eq!(b, [0, 0], "{width} {mul}");
            }
        }
        assert_eq!(fallbacks(), 0);
    } else {
        same(&run(1536, false, true, true, &rows)?, &[]);
        assert_eq!(fallbacks(), 1);
        same(&run(1536, false, true, false, &rows)?, &[]);
        assert_eq!(fallbacks(), 2);
    }
    Ok(())
}
