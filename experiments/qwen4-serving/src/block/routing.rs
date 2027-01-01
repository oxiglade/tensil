use cubecl_core::Compiler;
use cubecl_cpp::{shared::CppCompiler, target::Metal};
use metal::{
    BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, DeviceRef, MTLSize,
};
use std::io::{Error, ErrorKind, Result};

mod kernel;

/// Share across layers. Each stage encodes into the caller's command buffer.
pub struct Pipelines {
    route: ComputePipelineState,
    swiglu: ComputePipelineState,
    combine: ComputePipelineState,
}

fn encode(
    command: &CommandBufferRef,
    pipeline: &ComputePipelineState,
    rows: usize,
    groups_per_row: u64,
    buffers: &[(&BufferRef, u64)],
) -> Result<()> {
    if !(1..=16).contains(&rows)
        || buffers
            .iter()
            .any(|(b, width)| b.length() < rows as u64 * width * 4)
    {
        return Err(Error::new(ErrorKind::InvalidInput, "invalid MoE buffers"));
    }
    let encoder = command.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    for (slot, (buffer, _)) in buffers.iter().enumerate() {
        encoder.set_buffer(slot as u64, Some(buffer), 0);
    }
    encoder.dispatch_thread_groups(
        MTLSize::new(rows as u64 * groups_per_row, 1, 1),
        MTLSize::new(32, 1, 1),
    );
    encoder.end_encoding();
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
        let route = compile(kernel::ROUTE)?;
        if route.thread_execution_width() != 32 {
            return Err(Error::other("routing requires a 32-lane SIMD group"));
        }
        Ok(Self {
            route,
            swiglu: compile(kernel::SWIGLU)?,
            combine: compile(kernel::COMBINE)?,
        })
    }

    /// [rows, 256] logits to eight descending probabilities per row, renormalized.
    /// IDs are u32. An invalid softmax emits 256 for the expert bounds check.
    pub fn route(
        &self,
        command: &CommandBufferRef,
        rows: usize,
        scores: &BufferRef,
        ids: &BufferRef,
        weights: &BufferRef,
    ) -> Result<()> {
        encode(
            command,
            &self.route,
            rows,
            1,
            &[(scores, 256), (ids, 8), (weights, 8)],
        )
    }

    pub fn swiglu(
        &self,
        command: &CommandBufferRef,
        rows: usize,
        gate: &BufferRef,
        up: &BufferRef,
    ) -> Result<()> {
        encode(
            command,
            &self.swiglu,
            rows,
            512 / 32,
            &[(gate, 512), (up, 512)],
        )
    }

    /// Accumulate the eight experts in route order, then add sigmoid(router) * shared.
    #[allow(clippy::too_many_arguments)]
    pub fn combine(
        &self,
        command: &CommandBufferRef,
        rows: usize,
        experts: &BufferRef,
        weights: &BufferRef,
        shared: &BufferRef,
        router: &BufferRef,
        out: &BufferRef,
    ) -> Result<()> {
        encode(
            command,
            &self.combine,
            rows,
            2048 / 32,
            &[
                (experts, 8 * 2048),
                (weights, 8),
                (shared, 2048),
                (router, 1),
                (out, 2048),
            ],
        )
    }
}
