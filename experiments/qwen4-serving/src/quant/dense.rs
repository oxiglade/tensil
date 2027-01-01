use super::Weights;
use metal::{
    Buffer, BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, DeviceRef,
    MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use qwen4_metal_delta::host::buffer;
use rlx_gguf::GgmlType;
use std::collections::HashMap;
use std::io::{Error, ErrorKind, Result};
use std::os::unix::fs::FileExt;
use std::slice;

mod kernel;

struct Matrix {
    weights: Buffer,
    kind: GgmlType,
    k: usize,
    n: usize,
}

pub(crate) struct Dense {
    matrices: HashMap<String, Matrix>,
    pipelines: HashMap<GgmlType, ComputePipelineState>,
}

impl Dense {
    pub fn prepare(w: &Weights, device: &DeviceRef) -> Result<Self> {
        let alloc = |bytes| buffer(device, bytes, MTLResourceOptions::StorageModeShared);
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let mut pipelines = HashMap::new();
        for kind in [GgmlType::Q6K, GgmlType::Q8_0, GgmlType::BF16, GgmlType::F32] {
            let lib = device
                .new_library_with_source(&kernel::source(kind)?, &options)
                .map_err(Error::other)?;
            let f = lib
                .get_function("dense_projection", None)
                .map_err(Error::other)?;
            pipelines.insert(
                kind,
                device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(Error::other)?,
            );
        }
        let mut matrices = HashMap::new();
        // Model::read pins both GGUF headers. Block 40 is the unused next-token predictor.
        for (name, t) in &w.model.tensors {
            if !(name.starts_with("blk.") || name.starts_with("output_hc_"))
                || name.starts_with("blk.40.")
                || name.ends_with("conv1d.weight")
                || name.ends_with("attn_qkv_gate.weight")
            {
                continue;
            }
            let (k, n) = match *t.shape.as_slice() {
                [k, n] => (k, n),
                [k] if name.ends_with(".ffn_gate_inp_shexp.weight") => (k, 1),
                _ => continue,
            };
            if !pipelines.contains_key(&t.kind) || k > 8192 || n > 8192 || k % 256 != 0 {
                return Err(Error::new(ErrorKind::InvalidData, name.clone()));
            }
            let weights = alloc(t.bytes)?;
            // This fresh shared allocation has no GPU users until preparation finishes.
            let bytes =
                unsafe { slice::from_raw_parts_mut(weights.contents().cast(), t.bytes as usize) };
            w.files[t.shard].read_exact_at(bytes, t.offset)?;
            matrices.insert(
                name.clone(),
                Matrix {
                    weights,
                    kind: t.kind,
                    k: k as usize,
                    n: n as usize,
                },
            );
        }
        Ok(Self {
            matrices,
            pipelines,
        })
    }

    fn matrix(&self, layer: usize, key: &str) -> Result<&Matrix> {
        let name = if key.starts_with("output_hc_") {
            key.to_owned()
        } else {
            format!("blk.{layer}.{key}")
        };
        self.matrices
            .get(&name)
            .ok_or_else(|| Error::new(ErrorKind::NotFound, name))
    }

    /// Encode contiguous FP32 rows on the caller's device, with no active encoder.
    /// The caller owns synchronization and must keep the two buffer ranges disjoint.
    pub fn encode(
        &self,
        cmd: &CommandBufferRef,
        layer: usize,
        key: &str,
        rows: usize,
        x: &BufferRef,
        y: &BufferRef,
    ) -> Result<()> {
        let m = self.matrix(layer, key)?;
        if !(1..=16).contains(&rows)
            || x.length() < (rows * m.k * 4) as u64
            || y.length() < (rows * m.n * 4) as u64
            || std::ptr::eq(x, y)
            || !matches!(
                cmd.status(),
                MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
            )
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid dense command or buffers",
            ));
        }
        let shape = [m.k as u32, m.n as u32, rows as u32];
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pipelines[&m.kind]);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(y), 0);
        enc.set_buffer(2, Some(&m.weights), 0);
        enc.set_bytes(
            3,
            std::mem::size_of_val(&shape) as u64,
            shape.as_ptr().cast(),
        );
        enc.dispatch_threads(
            MTLSize::new(m.n as u64, rows.div_ceil(kernel::ROWS) as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.end_encoding();
        Ok(())
    }
}
