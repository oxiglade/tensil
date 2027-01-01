//! Hyper-connection stages. All buffers are contiguous f32 at offset zero.
//! Use separate buffers for inputs and outputs. Only inject mutates streams.

mod kernel;

use metal::{
    BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, DeviceRef, MTLSize,
};
use std::io::{Error, ErrorKind, Result};

pub struct Hc {
    norm: ComputePipelineState,
    down: ComputePipelineState,
    head: ComputePipelineState,
    mix: ComputePipelineState,
    inject: ComputePipelineState,
}

impl Hc {
    pub fn new(device: &DeviceRef) -> Result<Self> {
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let compile = |name| -> Result<_> {
            let library = device
                .new_library_with_source(&kernel::source(name)?, &options)
                .map_err(Error::other)?;
            let function = library.get_function(name, None).map_err(Error::other)?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(Error::other)?;
            if pipeline.max_total_threads_per_threadgroup() < u64::from(kernel::THREADS)
                || (name == "hc_norm" && pipeline.thread_execution_width() != 32)
            {
                return Err(Error::other(format!("unsupported threadgroup for {name}")));
            }
            Ok(pipeline)
        };
        Ok(Self {
            norm: compile("hc_norm")?,
            down: compile("hc_down")?,
            head: compile("hc_head")?,
            mix: compile("hc_mix")?,
            inject: compile("hc_inject")?,
        })
    }

    /// Normalize each 2048-wide stream with the same [8192] scale across rows.
    pub fn normalize(
        &self,
        cmd: &CommandBufferRef,
        rows: usize,
        streams: &BufferRef,
        scale: &BufferRef,
        norm: &BufferRef,
    ) -> Result<()> {
        let n = elements(rows)?;
        encode(
            cmd,
            &self.norm,
            n / 2048,
            &[(streams, n), (scale, 8192), (norm, n)],
        )
    }

    /// Compact [T,260] to [T,256] SiLU and [T,4] gates. For output_hc pass
    /// [T,256] and None: the head projection has no gate columns.
    pub fn activate(
        &self,
        cmd: &CommandBufferRef,
        rows: usize,
        down: &BufferRef,
        low: &BufferRef,
        gates: Option<&BufferRef>,
    ) -> Result<()> {
        elements(rows)?;
        match gates {
            Some(gates) => encode(
                cmd,
                &self.down,
                rows,
                &[(down, rows * 260), (low, rows * 256), (gates, rows * 4)],
            ),
            None => encode(
                cmd,
                &self.head,
                rows,
                &[(down, rows * 256), (low, rows * 256)],
            ),
        }
    }

    /// Combine normalized streams and [T,8192] up logits into [T,2048].
    pub fn combine(
        &self,
        cmd: &CommandBufferRef,
        rows: usize,
        norm: &BufferRef,
        logits: &BufferRef,
        mixed: &BufferRef,
    ) -> Result<()> {
        let n = elements(rows)?;
        encode(
            cmd,
            &self.mix,
            rows * 8,
            &[(norm, n), (logits, n), (mixed, rows * 2048)],
        )
    }

    /// Add gated [T,2048] outputs to the original [T,8192] streams in place.
    pub fn inject(
        &self,
        cmd: &CommandBufferRef,
        rows: usize,
        streams: &BufferRef,
        gates: &BufferRef,
        output: &BufferRef,
    ) -> Result<()> {
        let n = elements(rows)?;
        encode(
            cmd,
            &self.inject,
            rows * 32,
            &[(streams, n), (gates, rows * 4), (output, rows * 2048)],
        )
    }
}

fn elements(rows: usize) -> Result<usize> {
    if !(1..=16).contains(&rows) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "HC requires 1..=16 rows",
        ));
    }
    Ok(rows * 8192)
}

fn encode(
    cmd: &CommandBufferRef,
    pipeline: &ComputePipelineState,
    groups: usize,
    buffers: &[(&BufferRef, usize)],
) -> Result<()> {
    for (slot, &(buffer, len)) in buffers.iter().enumerate() {
        if buffer.length() < (len * 4) as u64 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("short HC buffer {slot}: need {len} floats"),
            ));
        }
    }
    let encoder = cmd.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    for (slot, &(buffer, _)) in buffers.iter().enumerate() {
        encoder.set_buffer(slot as u64, Some(buffer), 0);
    }
    encoder.dispatch_thread_groups(
        MTLSize::new(groups as u64, 1, 1),
        MTLSize::new(kernel::THREADS.into(), 1, 1),
    );
    encoder.end_encoding();
    Ok(())
}

#[test]
fn synthetic_inject() -> Result<()> {
    use metal::{Device, MTLCommandBufferStatus, MTLResourceOptions};
    let device = Device::system_default().ok_or_else(|| Error::other("no Metal device"))?;
    let hc = Hc::new(&device)?;
    let upload = |x: &[f32]| {
        device.new_buffer_with_data(
            x.as_ptr().cast(),
            size_of_val(x) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let mut expected: Vec<_> = (0..8192).map(|i| i as f32 - 4096.).collect();
    let gates = [1., -2., 3., -4.];
    let output: Vec<_> = (0..2048).map(|i| (i % 37) as f32 - 18.).collect();
    let streams = upload(&expected);
    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    hc.inject(cmd, 1, &streams, &upload(&gates), &upload(&output))?;
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
    super::inject(&mut expected, &gates, &output);
    let actual = unsafe { std::slice::from_raw_parts(streams.contents().cast::<f32>(), 8192) };
    for (i, (&x, y)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(x, y, "stream element {i}");
    }
    Ok(())
}
