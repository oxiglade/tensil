use crate::Weights;
use ::metal::{
    Buffer, BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, DeviceRef,
    MTLResourceOptions, MTLSize, NSRange,
};
use cubecl_core::Compiler;
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use qwen4_metal_delta::host::buffer;
use std::io::{Error, ErrorKind, Result};

mod kernel;

const ROW_BYTES: u64 = 8192 * 4;
const HISTORY_BYTES: u64 = 9 * ROW_BYTES;

/// Nine normalized rows, oldest first. Clones retain an immutable device snapshot.
#[derive(Clone, Default)]
pub struct History(Option<(Buffer, u64)>);

pub struct Pipelines {
    gate: ComputePipelineState,
    conv: ComputePipelineState,
    scales: Buffer,
    taps: Buffer,
}

impl Pipelines {
    pub fn new(device: &DeviceRef, w: &Weights) -> Result<Self> {
        let upload = |names: &[&str], len: usize| -> Result<Buffer> {
            let dst = buffer(
                device,
                (names.len() * len * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )?;
            for (i, name) in names.iter().enumerate() {
                let values = w.tensor(1, name)?;
                if values.len() != len {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        format!("invalid PLE tensor {name}"),
                    ));
                }
                // Each tensor fills one disjoint slice of the new shared buffer.
                unsafe {
                    dst.contents()
                        .cast::<f32>()
                        .add(i * len)
                        .copy_from_nonoverlapping(values.as_ptr(), len);
                }
            }
            Ok(dst)
        };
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
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(Error::other)?;
            if pipeline.max_total_threads_per_threadgroup() < u64::from(kernel::THREADS)
                || (name == kernel::GATE && pipeline.thread_execution_width() != 32)
            {
                return Err(Error::other(format!("unsupported threadgroup for {name}")));
            }
            Ok(pipeline)
        };
        Ok(Self {
            gate: compile(kernel::GATE)?,
            conv: compile(kernel::CONV)?,
            scales: upload(
                &[
                    "ple_norm_key.weight",
                    "ple_norm_query.weight",
                    "ple_norm_conv.weight",
                ],
                8192,
            )?,
            taps: upload(&["ple_conv1d.weight"], 8192 * 4)?,
        })
    }

    /// Append 1..=16 consecutive rows. Streams and key are [T,8192], value is
    /// [T,2048], all contiguous f32 at offset zero. Submit in sequence order
    /// with retained references. Discard history if the command fails or is abandoned.
    pub fn encode(
        &self,
        cmd: &CommandBufferRef,
        rows: usize,
        streams: &BufferRef,
        key: &BufferRef,
        value: &BufferRef,
        history: &mut History,
    ) -> Result<()> {
        let rows = rows as u64;
        if !(1..=16).contains(&rows)
            || streams.length() < rows * ROW_BYTES
            || key.length() < rows * ROW_BYTES
            || value.length() < rows * 2048 * 4
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid PLE rows or buffers",
            ));
        }

        // [9 previous normalized | T new normalized | T gated]. The next
        // checkpoint starts T rows into this buffer, even for short batches.
        let work = buffer(
            streams.device(),
            HISTORY_BYTES + 2 * rows * ROW_BYTES,
            MTLResourceOptions::StorageModePrivate,
        )?;
        let blit = cmd.new_blit_command_encoder();
        if let Some((saved, offset)) = &history.0 {
            blit.copy_from_buffer(saved, *offset, &work, 0, HISTORY_BYTES);
        } else {
            blit.fill_buffer(&work, NSRange::new(0, HISTORY_BYTES), 0);
        }
        blit.end_encoding();

        let dispatch = |pipeline: &ComputePipelineState, groups, buffers: &[&BufferRef]| {
            let encoder = cmd.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            for (slot, &buf) in buffers.iter().enumerate() {
                encoder.set_buffer(slot as u64, Some(buf), 0);
            }
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(kernel::THREADS.into(), 1, 1),
            );
            encoder.end_encoding();
        };
        dispatch(
            &self.gate,
            rows * 4,
            &[streams, key, value, &self.scales, &work],
        );
        dispatch(&self.conv, rows * 32, &[streams, &self.taps, &work]);
        history.0 = Some((work, rows * ROW_BYTES));
        Ok(())
    }
}
