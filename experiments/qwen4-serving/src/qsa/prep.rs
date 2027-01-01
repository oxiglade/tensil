mod kernel;

use super::rotation;
use metal::{
    BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, DeviceRef, MTLSize,
};
use std::io::{Error, ErrorKind, Result};

pub struct Prep(ComputePipelineState);

/// Distinct contiguous f32 buffers at offset zero. V bypasses preparation.
pub struct Buffers<'a> {
    pub sums: &'a BufferRef, // [T,128]
    pub iq: &'a BufferRef,   // [T,4,128], in place
    pub qg: &'a BufferRef,   // [T,16,2,256], only Q changes
    pub k: &'a BufferRef,    // [T,2,256], in place
    pub ik_norm: &'a BufferRef,
    pub iq_norm: &'a BufferRef,
    pub q_norm: &'a BufferRef,
    pub k_norm: &'a BufferRef,
    pub pending: &'a BufferRef, // [128], in place
    pub pools: &'a BufferRef,   // [completed,128], at most four rows
}

impl Prep {
    pub fn new(device: &DeviceRef) -> Result<Self> {
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let lib = device
            .new_library_with_source(&kernel::source()?, &options)
            .map_err(Error::other)?;
        let function = lib.get_function(kernel::NAME, None).map_err(Error::other)?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(Error::other)?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < 32
        {
            return Err(Error::other("QSA preparation requires SIMD32"));
        }
        Ok(Self(pipeline))
    }

    /// At a checkpoint of length n, save/restore the 128 pending floats after
    /// completion if n % 4 != 0. Otherwise pending is empty and its input ignored.
    pub fn encode(
        &self,
        cmd: &CommandBufferRef,
        start: usize,
        rows: usize,
        b: Buffers<'_>,
    ) -> Result<()> {
        if !(1..=16).contains(&rows) || start.checked_add(rows).is_none() {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid QSA row range"));
        }
        let offset = start % 4;
        let completed = (offset + rows) / 4;
        let buffers = [
            (b.sums, rows * 128),
            (b.iq, rows * 512),
            (b.qg, rows * 8192),
            (b.k, rows * 512),
            (b.ik_norm, 128),
            (b.iq_norm, 128),
            (b.q_norm, 256),
            (b.k_norm, 256),
            (b.pending, 128),
            (b.pools, completed * 128),
        ];
        for (slot, (buffer, len)) in buffers.iter().enumerate() {
            if buffer.length() < (len * 4) as u64 {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("short QSA prep buffer {slot}: need {len} floats"),
                ));
            }
        }
        let mut rot = [[[0.0; 2]; 32]; 16];
        for (i, dst) in rot[..rows].iter_mut().enumerate() {
            *dst = rotation(start + i);
        }
        let mut pool_rot = [[[0.0; 2]; 32]; 4];
        for (i, dst) in pool_rot[..completed].iter_mut().enumerate() {
            let pos = start - offset + 4 * i;
            *dst = if pos < start {
                rotation(pos)
            } else {
                rot[pos - start]
            };
        }
        let dims = [rows as u32, offset as u32];
        let encoder = cmd.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.0);
        for (slot, (buffer, _)) in buffers.into_iter().enumerate() {
            encoder.set_buffer(slot as u64, Some(buffer), 0);
        }
        encoder.set_bytes(10, size_of_val(&rot[..rows]) as u64, rot.as_ptr().cast());
        encoder.set_bytes(
            11,
            size_of_val(&pool_rot[..completed.max(1)]) as u64,
            pool_rot.as_ptr().cast(),
        );
        encoder.set_bytes(12, size_of_val(&dims) as u64, dims.as_ptr().cast());
        encoder.dispatch_thread_groups(
            MTLSize::new((22 * rows + 1) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        encoder.end_encoding();
        Ok(())
    }
}
