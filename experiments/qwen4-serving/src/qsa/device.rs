use metal::{
    Buffer, BufferRef, CommandBuffer, CommandBufferRef, CommandQueue, CompileOptions,
    ComputePipelineState, Device, DeviceRef, MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use objc::rc::autoreleasepool;
use qwen4_metal_select::{index_scores_source, sparse_rows_source};
use std::{io, sync::OnceLock};

mod pack;

const MAX_BATCH: usize = 16;

struct Pipelines {
    queue: CommandQueue,
    index: ComputePipelineState,
    select: ComputePipelineState,
    pack: ComputePipelineState,
    partial: ComputePipelineState,
    packed: ComputePipelineState,
    merge: ComputePipelineState,
}

impl Pipelines {
    fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let compile = |(name, source): (&str, String)| {
            let library = device.new_library_with_source(&source, &options)?;
            let function = library.get_function(name, None)?;
            let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < 256
            {
                return Err(format!("{name} requires SIMD32 and 256 threads per group"));
            }
            Ok(pipeline)
        };
        let [partial, merge, packed] = metal_qsa::sources();
        Ok(Self {
            queue: device.new_command_queue(),
            index: compile(("index_scores", index_scores_source()))?,
            select: compile(("sparse_rows", sparse_rows_source()))?,
            pack: compile(("pack_kv", pack::source()?))?,
            partial: compile(partial)?,
            packed: compile(packed)?,
            merge: compile(merge)?,
        })
    }
}

fn buffer(device: &DeviceRef, words: usize) -> io::Result<Buffer> {
    qwen4_metal_delta::host::buffer(
        device,
        (words * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn write<T: Copy>(buffer: &Buffer, offset: usize, data: &[T]) {
    let bytes = size_of_val(data);
    assert!(offset * 4 + bytes <= buffer.length() as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr().cast::<u8>(),
            buffer.contents().cast::<u8>().add(offset * 4),
            bytes,
        );
    }
}

fn pack(k: &[f32], v: &[f32]) -> [u32; 272] {
    let mut row = [0; 272];
    for (out, block) in row
        .chunks_exact_mut(17)
        .zip(k.chunks_exact(64).chain(v.chunks_exact(64)))
    {
        let scale = block.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0;
        out[0] = scale.to_bits();
        if scale != 0.0 {
            for (i, &x) in block.iter().enumerate() {
                let code = (x / scale).round() as i8;
                out[1 + i / 4] |= (code as u8 as u32) << (8 * (i % 4));
            }
        }
    }
    row
}

pub struct State {
    pipelines: &'static Pipelines,
    capacity: usize,
    next: usize,
    pending: Option<(CommandBuffer, usize)>,
    k: Buffer,
    v: Buffer,
    history: Option<(Buffer, Buffer)>,
    pooled: Buffer,
    iq: Buffer,
    qg: Buffer,
    dims: Buffer,
    scores: Buffer,
    ids: Buffer,
    count: Buffer,
    scratch: Buffer,
    output: Buffer,
}

impl State {
    pub fn rewind(&mut self, len: usize) {
        assert!(self.pending.is_none() && len <= self.next);
        self.next = len;
    }

    pub fn new(capacity: usize, int8: bool) -> io::Result<Self> {
        if !(1..=262_147).contains(&capacity) {
            return Err(io::Error::other("invalid Metal QSA capacity"));
        }
        static PIPELINES: OnceLock<Result<Pipelines, String>> = OnceLock::new();
        let pipelines = PIPELINES
            .get_or_init(|| autoreleasepool(Pipelines::new))
            .as_ref()
            .map_err(|e| io::Error::other(e.clone()))?;
        let alloc = |words| buffer(pipelines.queue.device(), words);
        let history = if int8 {
            let offsets: Vec<u32> = (0..capacity.div_ceil(256) as u32)
                .map(|p| p * 256 * 272)
                .collect();
            let pages = alloc(offsets.len())?;
            write(&pages, 0, &offsets);
            Some((pages, alloc(capacity * 272)?))
        } else {
            None
        };
        let batch = capacity.min(MAX_BATCH);
        let rows = if int8 { batch } else { capacity };
        let groups = (capacity / 4).max(1);
        Ok(Self {
            pipelines,
            capacity,
            next: 0,
            pending: None,
            k: alloc(rows * 512)?,
            v: alloc(rows * 512)?,
            history,
            pooled: alloc(groups * 128)?,
            iq: alloc(128)?,
            qg: alloc(batch * 8192)?,
            dims: alloc(3)?,
            scores: alloc(batch * groups)?,
            ids: alloc(batch * 2051)?,
            count: alloc(batch * 2)?,
            scratch: alloc(batch * 33 * 16 * 258)?,
            output: alloc(batch * 4096)?,
        })
    }

    pub fn batch(
        &mut self,
        pos: usize,
        iq: &[f32],
        pools: &[f32],
        qg: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<Vec<f32>> {
        autoreleasepool(|| {
            let command = self.pipelines.queue.new_command_buffer();
            self.encode(command, pos, iq, pools, qg, k, v)?;
            command.commit();
            command.wait_until_completed();
            self.finish(command)?;
            Ok(unsafe {
                std::slice::from_raw_parts(self.output.contents().cast::<f32>(), qg.len() / 2)
            }
            .to_vec())
        })
    }

    fn validate(&self, command: &CommandBufferRef, pos: usize, batch: usize) -> io::Result<()> {
        if self.pending.is_some()
            || !matches!(
                command.status(),
                MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
            )
        {
            return Err(io::Error::other("Metal QSA command already pending"));
        }
        if !(1..=MAX_BATCH).contains(&batch) || pos != self.next || batch > self.capacity - pos {
            return Err(io::Error::other("invalid Metal QSA append position"));
        }
        Ok(())
    }

    /// Encode chronological rows into an uncommitted command. The first B*4096
    /// output floats are valid until reuse. Call finish after command completion.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        command: &CommandBufferRef,
        pos: usize,
        iq: &[f32],
        pools: &[f32],
        qg: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<&BufferRef> {
        let batch = qg.len() / 8192;
        self.validate(command, pos, batch)?;
        let groups = (pos + batch) / 4;
        if iq.is_empty()
            || !iq.len().is_multiple_of(batch * 128)
            || qg.len() != batch * 8192
            || k.len() != batch * 512
            || v.len() != batch * 512
            || pools.len() != (groups - pos / 4) * 128
        {
            return Err(io::Error::other("invalid Metal QSA input shape"));
        }
        let p = self.pipelines;
        if size_of_val(iq) > self.iq.length() as usize {
            self.iq = buffer(p.queue.device(), iq.len())?;
        }
        write(&self.pooled, pos / 4 * 128, pools);
        write(&self.iq, 0, iq);
        write(&self.qg, 0, qg);
        // Later queries in this command see packed history; each query's own row stays exact.
        if let Some((_, arena)) = &self.history {
            for (b, (key, value)) in k.chunks_exact(512).zip(v.chunks_exact(512)).enumerate() {
                write(arena, (pos + b) * 272, &pack(key, value));
            }
        }
        let offset = if self.history.is_some() { 0 } else { pos * 512 };
        write(&self.k, offset, k);
        write(&self.v, offset, v);
        self.dispatch(
            command,
            pos,
            batch,
            iq.len() / (batch * 128),
            [&self.iq, &self.qg, &self.k, &self.v],
        );
        Ok(self.record(command, batch))
    }

    /// Inputs are contiguous f32 rows of widths 512, 8192, 512 and 512 for IQ,
    /// QG, K and V. Pools contains only newly completed groups of 128 floats.
    /// Call finish after command completion, as for encode.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_device(
        &mut self,
        command: &CommandBufferRef,
        pos: usize,
        rows: usize,
        iq: &BufferRef,
        pools: &BufferRef,
        qg: &BufferRef,
        k: &BufferRef,
        v: &BufferRef,
    ) -> io::Result<&BufferRef> {
        self.validate(command, pos, rows)?;
        let pool_bytes = ((pos + rows) / 4 - pos / 4) as u64 * 128 * 4;
        let kv_bytes = rows as u64 * 512 * 4;
        if iq.length() < kv_bytes
            || pools.length() < pool_bytes
            || qg.length() < rows as u64 * 8192 * 4
            || k.length() < kv_bytes
            || v.length() < kv_bytes
        {
            return Err(io::Error::other("invalid Metal QSA input shape"));
        }
        if pool_bytes != 0 || self.history.is_none() {
            let blit = command.new_blit_command_encoder();
            if pool_bytes != 0 {
                blit.copy_from_buffer(
                    pools,
                    0,
                    &self.pooled,
                    (pos / 4) as u64 * 128 * 4,
                    pool_bytes,
                );
            }
            if self.history.is_none() {
                let offset = pos as u64 * 512 * 4;
                blit.copy_from_buffer(k, 0, &self.k, offset, kv_bytes);
                blit.copy_from_buffer(v, 0, &self.v, offset, kv_bytes);
            }
            blit.end_encoding();
        }
        if let Some((_, arena)) = &self.history {
            let enc = command.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pipelines.pack);
            enc.set_buffer(0, Some(k), 0);
            enc.set_buffer(1, Some(v), 0);
            enc.set_buffer(2, Some(arena), pos as u64 * 272 * 4);
            enc.dispatch_threads(
                MTLSize::new(rows as u64 * 16, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
            // Each query still reads its own unquantized row from this batch.
            self.dispatch(command, pos, rows, 4, [iq, qg, k, v]);
        } else {
            self.dispatch(command, pos, rows, 4, [iq, qg, &self.k, &self.v]);
        }
        Ok(self.record(command, rows))
    }

    fn dispatch(
        &self,
        command: &CommandBufferRef,
        pos: usize,
        batch: usize,
        heads: usize,
        [iq, qg, k, v]: [&BufferRef; 4],
    ) {
        let p = self.pipelines;
        let end = pos + batch;
        let groups = end / 4;
        write(
            &self.dims,
            0,
            &[(pos + 1) as u32, heads as u32, groups as u32],
        );
        let dispatch = |pipeline: &ComputePipelineState, x, y, buffers: &[&BufferRef]| {
            let encoder = command.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            for (i, buf) in buffers.iter().enumerate() {
                encoder.set_buffer(i as u64, Some(buf), 0);
            }
            encoder
                .dispatch_thread_groups(MTLSize::new(x, y, batch as u64), MTLSize::new(256, 1, 1));
            encoder.end_encoding();
        };
        if groups != 0 {
            dispatch(
                &p.index,
                groups.div_ceil(256) as u64,
                1,
                &[iq, &self.pooled, &self.dims, &self.scores],
            );
        }
        dispatch(
            &p.select,
            1,
            1,
            &[&self.scores, &self.dims, &self.ids, &self.count],
        );
        let args: [&BufferRef; 6] = [qg, k, v, &self.ids, &self.count, &self.scratch];
        let splits = end.min(2051).div_ceil(64) as u64;
        if let Some((pages, arena)) = &self.history {
            let [q, k, v, ids, count, tmp] = args;
            dispatch(
                &p.packed,
                2,
                splits,
                &[q, k, v, ids, count, tmp, pages, arena],
            );
        } else {
            dispatch(&p.partial, 2, splits, &args);
        }
        dispatch(
            &p.merge,
            16,
            1,
            &[qg, &self.scratch, &self.count, &self.output],
        );
    }

    fn record(&mut self, command: &CommandBufferRef, batch: usize) -> &BufferRef {
        self.pending = Some((command.to_owned(), batch));
        &self.output
    }

    pub fn finish(&mut self, command: &CommandBufferRef) -> io::Result<()> {
        let Some((pending, batch)) = &self.pending else {
            return Err(io::Error::other("no pending Metal QSA command"));
        };
        let status = command.status();
        if !std::ptr::eq(&**pending, command)
            || !matches!(
                status,
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            )
        {
            return Err(io::Error::other("expected completed Metal QSA command"));
        }
        let batch = *batch;
        self.pending = None;
        if status == MTLCommandBufferStatus::Error {
            return Err(io::Error::other("Metal QSA command failed"));
        }
        let counts =
            unsafe { std::slice::from_raw_parts(self.count.contents().cast::<u32>(), batch * 2) };
        if counts.chunks_exact(2).any(|pair| pair[0] > 2051) {
            return Err(io::Error::other("invalid Metal QSA selection"));
        }
        self.next += batch;
        Ok(())
    }
}
