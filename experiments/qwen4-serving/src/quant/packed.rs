use super::Weights;
use rlx_gguf::GgmlType;
use std::io::{self, Error, ErrorKind};
use std::os::unix::fs::FileExt;

mod kernel;

fn pairs(ids: &[[u32; 8]]) -> Vec<[u32; 3]> {
    let mut routes: Vec<_> = ids.as_flattened().iter().copied().zip(0u32..).collect();
    routes.sort_unstable();
    let mut groups = Vec::with_capacity(routes.len());
    for runs in routes.chunk_by(|a, b| a.0 == b.0) {
        for pair in runs.chunks(2) {
            // Repeating the route marks a singleton, not a second output writer.
            groups.push([pair[0].0, pair[0].1, pair[pair.len() - 1].1]);
        }
    }
    groups
}

fn read_dense(w: &Weights, name: &str, data: &mut [u8]) -> io::Result<()> {
    let t = w
        .model
        .tensors
        .get(name)
        .ok_or_else(|| Error::other(name.to_owned()))?;
    let (kind, row, n) = if name == "output.weight" {
        (GgmlType::Q6K, 1680, 248320)
    } else {
        (GgmlType::Q5K, 1408, 12288)
    };
    if t.kind != kind
        || t.shape != [2048, n]
        || t.row_bytes != row
        || t.bytes != data.len() as u64
        || data.len() != row * n as usize
    {
        return Err(Error::new(ErrorKind::InvalidData, name.to_owned()));
    }
    w.files[t.shard].read_exact_at(data, t.offset)
}

fn bank<'a>(w: &'a Weights, layer: usize, part: &str) -> io::Result<&'a crate::gguf::Tensor> {
    let name = format!("blk.{layer}.ffn_{part}_exps.weight");
    let t = w
        .model
        .tensors
        .get(&name)
        .ok_or_else(|| Error::other(name.clone()))?;
    let (kind, row, k, n) = match (part == "down", layer < 24) {
        (false, true) => (GgmlType::IQ2XS, 592, 2048, 512),
        (false, false) => (GgmlType::IQ2S, 656, 2048, 512),
        (true, true) => (GgmlType::IQ2S, 164, 512, 2048),
        (true, false) => (GgmlType::IQ3XXS, 196, 512, 2048),
    };
    if layer >= 40
        || t.kind != kind
        || t.shape != [k, n, 256]
        || t.row_bytes != row
        || t.bytes != row as u64 * n * 256
    {
        return Err(Error::new(ErrorKind::InvalidData, name));
    }
    Ok(t)
}

mod gpu {
    use super::*;
    use metal::*;
    use std::slice;

    pub struct GateUp {
        queue: CommandQueue,
        formats: [(ComputePipelineState, Buffer); 3],
        grouped: [ComputePipelineState; 3],
        swiglu: ComputePipelineState,
        banks: Vec<[Buffer; 3]>,
        qkvz: Vec<Buffer>,
        vocabulary: Buffer,
        q5: [ComputePipelineState; 2],
        q6: ComputePipelineState,
        dense_out: Buffer,
        input: Buffer,
        out: [Buffer; 2],
        error: Buffer,
    }

    impl GateUp {
        pub fn prepare(w: &Weights) -> io::Result<Self> {
            let device = Device::system_default().ok_or_else(|| Error::other("no Metal device"))?;
            let options = CompileOptions::new();
            options.set_fast_math_enabled(false);
            let alloc = |len| {
                qwen4_metal_delta::host::buffer(&device, len, MTLResourceOptions::StorageModeShared)
            };
            use cubecl_core::Compiler;
            use cubecl_cpp::{shared::CppCompiler, target::Metal};
            use rlx_gguf::iq_grids::{IQ2S_GRID, IQ2XS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
            let compile = |name: &'static str| -> io::Result<_> {
                let src = CppCompiler::<Metal>::default()
                    .compile(kernel::definition(name), &Default::default())
                    .map_err(|e| Error::other(format!("{e:?}")))?
                    .source;
                let lib = device
                    .new_library_with_source(&src, &options)
                    .map_err(Error::other)?;
                let f = lib.get_function(name, None).map_err(Error::other)?;
                device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(Error::other)
            };
            let indexed = |name, grid: &[u8], signs: &[u8]| -> io::Result<_> {
                let lut = [grid, signs].concat();
                let buffer = alloc(lut.len() as u64)?;
                unsafe {
                    buffer
                        .contents()
                        .cast::<u8>()
                        .copy_from_nonoverlapping(lut.as_ptr(), lut.len())
                };
                Ok((compile(name)?, buffer))
            };
            let formats = [
                indexed(
                    "project_iq2xs",
                    IQ2XS_GRID.map(u64::to_le_bytes).as_flattened(),
                    &KSIGNS_IQ2XS,
                )?,
                indexed(
                    "project_iq2s",
                    IQ2S_GRID.map(u64::to_le_bytes).as_flattened(),
                    &[],
                )?,
                indexed(
                    "project_iq3xxs",
                    IQ3XXS_GRID.map(u32::to_le_bytes).as_flattened(),
                    &KSIGNS_IQ2XS,
                )?,
            ];
            let swiglu = compile("swiglu")?;
            let q5 = [compile("project_q5")?, compile("project_q5_batch")?];
            let q6 = compile("project_q6")?;
            let dense = |name: &str, len| -> io::Result<_> {
                let buffer = alloc(len)?;
                let data =
                    unsafe { slice::from_raw_parts_mut(buffer.contents().cast(), len as usize) };
                read_dense(w, name, data)?;
                Ok(buffer)
            };
            let vocabulary = dense("output.weight", 248320 * 1680)?;
            let mut qkvz = Vec::with_capacity(30);
            let mut banks = Vec::with_capacity(40);
            for layer in 0..40 {
                if layer % 4 != 3 {
                    qkvz.push(dense(
                        &format!("blk.{layer}.attn_qkv_gate.weight"),
                        12288 * 1408,
                    )?);
                }
                let load = |part| -> io::Result<_> {
                    let t = bank(w, layer, part)?;
                    let buffer = alloc(t.bytes)?;
                    // This shared allocation has no device readers until prepare returns.
                    let data = unsafe {
                        slice::from_raw_parts_mut(buffer.contents().cast(), t.bytes as usize)
                    };
                    w.files[t.shard].read_exact_at(data, t.offset)?;
                    Ok(buffer)
                };
                banks.push([load("gate")?, load("up")?, load("down")?]);
            }
            Ok(Self {
                queue: device.new_command_queue(),
                formats,
                grouped: [
                    compile("grouped_iq2xs")?,
                    compile("grouped_iq2s")?,
                    compile("grouped_iq3xxs")?,
                ],
                swiglu,
                banks,
                q5,
                q6,
                qkvz,
                vocabulary,
                dense_out: alloc(16 * 8 * 2048 * 4)?,
                input: alloc(16 * 2048 * 4)?,
                out: [alloc(16 * 4096 * 4)?, alloc(16 * 4096 * 4)?],
                error: alloc(4)?,
            })
        }

        pub fn queue(&self) -> &CommandQueueRef {
            &self.queue
        }

        /// Encode row-major f32 [rows, 2048] -> [rows, 12288] without submitting.
        pub fn encode_qkvz(
            &self,
            cmd: &CommandBufferRef,
            layer: usize,
            input: &BufferRef,
            output: &BufferRef,
            rows: usize,
        ) -> io::Result<()> {
            if layer >= 40 || layer % 4 == 3 {
                return Err(Error::new(ErrorKind::InvalidInput, "expected linear layer"));
            }
            Self::encode_dense(
                cmd,
                input,
                output,
                rows,
                &self.q5[usize::from(rows > 1)],
                &self.qkvz[layer - layer / 4],
                12288,
            )
        }

        pub fn encode_logits(
            &self,
            cmd: &CommandBufferRef,
            input: &BufferRef,
            output: &BufferRef,
        ) -> io::Result<()> {
            Self::encode_dense(cmd, input, output, 1, &self.q6, &self.vocabulary, 248320)
        }

        fn encode_dense(
            cmd: &CommandBufferRef,
            input: &BufferRef,
            output: &BufferRef,
            rows: usize,
            pipeline: &ComputePipelineState,
            weights: &BufferRef,
            n: u64,
        ) -> io::Result<()> {
            if !(1..=16).contains(&rows)
                || input.length() < rows as u64 * 2048 * 4
                || output.length() < rows as u64 * n * 4
                || std::ptr::eq(input, output)
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "invalid dense buffers or row count",
                ));
            }
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipeline);
            enc.set_buffer(0, Some(input), 0);
            enc.set_buffer(1, Some(output), 0);
            enc.set_buffer(2, Some(weights), 0);
            enc.set_bytes(3, 4, (rows as u32).to_ne_bytes().as_ptr().cast());
            enc.dispatch_threads(MTLSize::new(n, 1, 1), MTLSize::new(32, 1, 1));
            enc.end_encoding();
            Ok(())
        }

        pub fn qkvz(&mut self, layer: usize, x: &[f32]) -> io::Result<Vec<f32>> {
            self.dispatch_dense(&[x], |cmd| {
                self.encode_qkvz(cmd, layer, &self.input, &self.dense_out, 1)
            })?;
            Ok(unsafe { slice::from_raw_parts(self.dense_out.contents().cast(), 12288) }.to_vec())
        }

        pub fn qkvz_batch(&mut self, layer: usize, x: &[&[f32]]) -> io::Result<Vec<Vec<f32>>> {
            if let [row] = x {
                return Ok(vec![self.qkvz(layer, row)?]);
            }
            self.dispatch_dense(x, |cmd| {
                self.encode_qkvz(cmd, layer, &self.input, &self.dense_out, x.len())
            })?;
            let rows = unsafe {
                slice::from_raw_parts(self.dense_out.contents().cast::<f32>(), x.len() * 12288)
            };
            Ok(rows.chunks_exact(12288).map(<[f32]>::to_vec).collect())
        }

        pub fn logits(&mut self, x: &[f32]) -> io::Result<Vec<f32>> {
            self.dispatch_dense(&[x], |cmd| {
                self.encode_logits(cmd, &self.input, &self.dense_out)
            })?;
            Ok(unsafe { slice::from_raw_parts(self.dense_out.contents().cast(), 248320) }.to_vec())
        }

        fn dispatch_dense(
            &self,
            x: &[&[f32]],
            encode: impl FnOnce(&CommandBufferRef) -> io::Result<()>,
        ) -> io::Result<()> {
            if !(1..=16).contains(&x.len()) || x.iter().any(|row| row.len() != 2048) {
                return Err(Error::new(ErrorKind::InvalidInput, "invalid dense input"));
            }
            let input = self.input.contents().cast::<f32>();
            for (i, row) in x.iter().enumerate() {
                unsafe {
                    input
                        .add(i * 2048)
                        .copy_from_nonoverlapping(row.as_ptr(), 2048)
                };
            }
            objc::rc::autoreleasepool(|| {
                let cmd = self.queue().new_command_buffer();
                encode(cmd)?;
                cmd.commit();
                cmd.wait_until_completed();
                if cmd.status() != MTLCommandBufferStatus::Completed {
                    return Err(Error::other("Metal dense projection failed"));
                }
                Ok(())
            })
        }

        /// Encode once before the first expert layer. All layers share a sticky error flag.
        pub fn reset_expert_error(&self, cmd: &CommandBufferRef) {
            let enc = cmd.new_blit_command_encoder();
            enc.fill_buffer(&self.error, NSRange::new(0, 4), 0);
            enc.end_encoding();
        }

        /// Call after command completion, before reusing the flag for another command.
        pub fn check_expert_error(&self) -> io::Result<()> {
            if unsafe { self.error.contents().cast::<u32>().read() } != 0 {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "invalid Metal expert ID",
                ));
            }
            Ok(())
        }

        /// Encode [rows, 2048] and [rows, 8] IDs into [rows, 8, 2048] on this queue.
        pub fn encode_experts(
            &self,
            cmd: &CommandBufferRef,
            layer: usize,
            input: &BufferRef,
            ids: &BufferRef,
            output: &BufferRef,
            rows: usize,
        ) -> io::Result<()> {
            if layer >= self.banks.len()
                || !(1..=16).contains(&rows)
                || input.length() < rows as u64 * 2048 * 4
                || ids.length() < rows as u64 * 8 * 4
                || output.length() < rows as u64 * 8 * 2048 * 4
                || std::ptr::eq(ids, output)
                || std::ptr::eq(input, output)
            {
                return Err(Error::new(ErrorKind::InvalidInput, "invalid expert input"));
            }
            let enc = cmd.new_compute_command_encoder();
            enc.set_buffer(2, Some(ids), 0);
            self.encode_routes(enc, layer, input, output, rows, None);
            enc.end_encoding();
            Ok(())
        }

        fn encode_routes(
            &self,
            enc: &ComputeCommandEncoderRef,
            layer: usize,
            input: &BufferRef,
            output: &BufferRef,
            rows: usize,
            groups: Option<usize>,
        ) {
            // Down uses IQ2S after IQ2XS, or IQ3XXS after IQ2S.
            let format = usize::from(layer >= 24);
            let (pipeline, down, count, tokens) = match groups {
                Some(n) => (
                    &self.grouped[format],
                    &self.grouped[format + 1],
                    n as u64,
                    1,
                ),
                None => (
                    &self.formats[format].0,
                    &self.formats[format + 1].0,
                    8,
                    rows as u64,
                ),
            };
            let spec = [2048u32, 512, 256, 8, 0];
            let down_spec = [512u32, 2048, 256, 8, 1];
            enc.set_compute_pipeline_state(pipeline);
            enc.set_buffer(0, Some(input), 0);
            enc.set_buffer(4, Some(&self.formats[format].1), 0);
            enc.set_buffer(5, Some(&self.error), 0);
            enc.set_bytes(6, 20, spec.as_ptr().cast());
            for (bank, out) in self.banks[layer][..2].iter().zip(&self.out) {
                enc.set_buffer(1, Some(out), 0);
                enc.set_buffer(3, Some(bank), 0);
                enc.dispatch_threads(MTLSize::new(512, count, tokens), MTLSize::new(32, 1, 1));
            }
            // The serial encoder orders both writes before in-place SwiGLU.
            enc.set_compute_pipeline_state(&self.swiglu);
            enc.set_buffer(0, Some(&self.out[1]), 0);
            enc.set_buffer(1, Some(&self.out[0]), 0);
            enc.dispatch_threads(
                MTLSize::new(4096 * rows as u64, 1, 1),
                MTLSize::new(32, 1, 1),
            );

            enc.set_compute_pipeline_state(down);
            enc.set_buffer(0, Some(&self.out[0]), 0);
            enc.set_buffer(1, Some(output), 0);
            enc.set_buffer(3, Some(&self.banks[layer][2]), 0);
            enc.set_buffer(4, Some(&self.formats[format + 1].1), 0);
            enc.set_bytes(6, 20, down_spec.as_ptr().cast());
            enc.dispatch_threads(MTLSize::new(2048, count, tokens), MTLSize::new(32, 1, 1));
        }

        pub fn project_rows(
            &mut self,
            layer: usize,
            x: &[&[f32]],
            ids: &[[u32; 8]],
        ) -> io::Result<&[[[f32; 2048]; 8]]> {
            if layer >= 40
                || !(1..=16).contains(&x.len())
                || x.len() != ids.len()
                || x.iter().any(|row| row.len() != 2048)
                || ids.as_flattened().iter().any(|&i| i >= 256)
            {
                return Err(Error::new(ErrorKind::InvalidInput, "invalid expert input"));
            }
            let groups = (x.len() > 1).then(|| pairs(ids));
            let routes = match &groups {
                Some(groups) => groups.as_flattened(),
                None => ids.as_flattened(),
            };
            objc::rc::autoreleasepool(|| -> io::Result<()> {
                let cmd = self.queue.new_command_buffer();
                self.reset_expert_error(cmd);
                let enc = cmd.new_compute_command_encoder();
                // The previous command completed before returning its output borrow.
                for (i, row) in x.iter().enumerate() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            row.as_ptr(),
                            self.input.contents().cast::<f32>().add(i * 2048),
                            2048,
                        )
                    };
                }
                enc.set_bytes(
                    2,
                    std::mem::size_of_val(routes) as u64,
                    routes.as_ptr().cast(),
                );
                self.encode_routes(
                    enc,
                    layer,
                    &self.input,
                    &self.dense_out,
                    x.len(),
                    groups.as_ref().map(Vec::len),
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                if cmd.status() != MTLCommandBufferStatus::Completed {
                    return Err(Error::other("Metal expert projection failed"));
                }
                self.check_expert_error()
            })?;
            // The completed rows fit in dense_out. This borrow excludes its next use.
            Ok(unsafe { slice::from_raw_parts(self.dense_out.contents().cast(), x.len()) })
        }
    }
}
pub use gpu::GateUp;
