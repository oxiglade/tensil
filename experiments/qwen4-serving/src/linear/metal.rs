use ::metal::{
    Buffer, BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, DeviceRef,
    MTLResourceOptions, MTLSize, NSRange,
};
use cubecl_core::Compiler;
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use std::io::{Error, ErrorKind, Result};
use std::sync::Arc;

mod kernel;

/// Oldest to newest, three raw samples per QKV channel. Clones share a checkpoint
/// until the next write. Submit commands in sequence order on one queue.
#[derive(Clone, Default)]
pub struct History(Option<Arc<Buffer>>);

/// Build once per device and share across layers and sequences.
pub struct Pipelines {
    conv: ComputePipelineState,
    gate: ComputePipelineState,
}

fn validate(
    rows: usize,
    weights: &BufferRef,
    count: u64,
    buffers: &[(&BufferRef, u64)],
) -> Result<()> {
    if !(1..=16).contains(&rows)
        || weights.length() < count * 4
        || buffers
            .iter()
            .any(|(b, width)| b.length() < rows as u64 * width * 4)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "invalid linear attention buffers",
        ));
    }
    Ok(())
}

impl Pipelines {
    pub fn new(device: &DeviceRef) -> Result<Self> {
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let compile = |name| -> Result<_> {
            let source = CppCompiler::<Metal>::default()
                .compile(kernel::definition(name), &Default::default())
                .map_err(|e| Error::other(format!("{e:?}")))?
                .source;
            let lib = device
                .new_library_with_source(&source, &options)
                .map_err(Error::other)?;
            let function = lib.get_function(name, None).map_err(Error::other)?;
            device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(Error::other)
        };
        let gate = compile(kernel::GATE)?;
        if gate.thread_execution_width() != 32 {
            return Err(Error::other(
                "linear attention requires a 32-lane SIMD group",
            ));
        }
        Ok(Self {
            conv: compile(kernel::CONV)?,
            gate,
        })
    }

    /// Encode [rows, 12288] and [8192, 4] taps into a separate [rows, 8192] buffer.
    /// Discard the mutated history if the command is abandoned or fails.
    pub fn convolve(
        &self,
        command: &CommandBufferRef,
        rows: usize,
        qkvz: &BufferRef,
        taps: &BufferRef,
        history: &mut History,
        qkv: &BufferRef,
    ) -> Result<()> {
        validate(rows, taps, 8192 * 4, &[(qkvz, 12288), (qkv, 8192)])?;
        if history.0.as_mut().and_then(Arc::get_mut).is_none() {
            let next = qwen4_metal_delta::host::buffer(
                qkvz.device(),
                8192 * 3 * 4,
                MTLResourceOptions::StorageModePrivate,
            )?;
            let blit = command.new_blit_command_encoder();
            if let Some(saved) = &history.0 {
                blit.copy_from_buffer(saved, 0, &next, 0, next.length());
            } else {
                blit.fill_buffer(&next, NSRange::new(0, next.length()), 0);
            }
            blit.end_encoding();
            history.0 = Some(Arc::new(next));
        }
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.conv);
        encoder.set_buffer(0, Some(qkvz), 0);
        encoder.set_buffer(1, Some(taps), 0);
        encoder.set_buffer(2, Some(history.0.as_ref().unwrap()), 0);
        encoder.set_buffer(3, Some(qkv), 0);
        encoder.set_bytes(4, 4, std::ptr::from_ref(&(rows as u32)).cast());
        encoder.dispatch_thread_groups(MTLSize::new(8192 / 32, 1, 1), MTLSize::new(32, 1, 1));
        encoder.end_encoding();
        Ok(())
    }

    /// RMS-normalize each 128-wide head and apply sigmoid(Z) from the original projection.
    pub fn gate(
        &self,
        command: &CommandBufferRef,
        rows: usize,
        qkvz: &BufferRef,
        norm: &BufferRef,
        delta: &BufferRef,
        out: &BufferRef,
    ) -> Result<()> {
        validate(
            rows,
            norm,
            128,
            &[(qkvz, 12288), (delta, 4096), (out, 4096)],
        )?;
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.gate);
        for (slot, buffer) in [qkvz, norm, delta, out].into_iter().enumerate() {
            encoder.set_buffer(slot as u64, Some(buffer), 0);
        }
        encoder.dispatch_thread_groups(MTLSize::new(32, rows as u64, 1), MTLSize::new(32, 1, 1));
        encoder.end_encoding();
        Ok(())
    }
}
