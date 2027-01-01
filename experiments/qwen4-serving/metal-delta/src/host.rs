use crate::{source, GROUPS, MAX_ROWS, THREADS};
use metal::{foreign_types::ForeignType, DeviceRef, MTLBuffer};
use metal::{
    Buffer, BufferRef, CommandBufferRef, CommandQueue, CompileOptions, ComputePipelineState,
    Device, MTLCommandBufferStatus, MTLResourceOptions, MTLSize, NSRange,
};
use objc::{rc::autoreleasepool, runtime::Sel, Message};
use std::cell::RefCell;
use std::io::{Error, ErrorKind, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

pub fn buffer(device: &DeviceRef, bytes: u64, options: MTLResourceOptions) -> Result<Buffer> {
    // Metal returns nil under memory pressure. Check it before constructing a Buffer.
    let ptr: *mut MTLBuffer = unsafe {
        device.send_message(
            Sel::register("newBufferWithLength:options:"),
            (bytes, options.bits()),
        )
    }
    .map_err(|e| Error::other(e.to_string()))?;
    if ptr.is_null() {
        return Err(Error::other(format!(
            "Metal could not allocate {bytes} bytes"
        )));
    }
    Ok(unsafe { Buffer::from_ptr(ptr) })
}

struct Runtime {
    queue: CommandQueue,
    pipeline: ComputePipelineState,
}

fn runtime() -> Result<&'static Runtime> {
    static RUNTIME: OnceLock<std::result::Result<Runtime, String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let device = Device::system_default().ok_or("no Metal device")?;
            let options = CompileOptions::new();
            options.set_fast_math_enabled(false);
            let library = device.new_library_with_source(&source(), &options)?;
            let function = library.get_function("qwen4_delta", None)?;
            let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
            if pipeline.thread_execution_width() != THREADS as u64 {
                return Err("delta requires a 32-lane SIMD group".into());
            }
            Ok(Runtime {
                queue: device.new_command_queue(),
                pipeline,
            })
        })
        .as_ref()
        .map_err(|e| Error::other(e.clone()))
}

struct Cache {
    buffer: Buffer,
    frozen: AtomicBool,
}

struct Staging {
    qkv: Buffer,
    ba: Buffer,
    out: Buffer,
}

/// One linear attention layer in one sequence. Drop it to discard the cache.
#[derive(Clone)]
pub struct MetalDelta {
    rate: Vec<f32>,
    bias: Vec<f32>,
    cache: Option<Arc<Cache>>,
}

impl MetalDelta {
    pub fn from_gguf(rate: Vec<f32>, bias: Vec<f32>) -> Result<Self> {
        if rate.len() != 32 || bias.len() != 32 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "expected 32 delta rates and biases",
            ));
        }
        Ok(Self {
            rate,
            bias,
            cache: None,
        })
    }

    /// Encode chronological f32 rows at offset zero on a retained default-device command.
    /// Order submissions for this cache, including before cloning or switching queues.
    /// Discard the session if the command is abandoned or fails. Output must not alias inputs.
    pub fn encode(
        &mut self,
        command: &CommandBufferRef,
        qkv: &BufferRef,
        ba: &BufferRef,
        out: &BufferRef,
        rows: usize,
    ) -> Result<()> {
        if !(1..=MAX_ROWS).contains(&rows)
            || qkv.length() < rows as u64 * 8192 * 4
            || ba.length() < rows as u64 * 64 * 4
            || out.length() < rows as u64 * 4096 * 4
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid delta device buffers",
            ));
        }
        let runtime = runtime()?;
        let writable = self
            .cache
            .as_mut()
            .and_then(Arc::get_mut)
            .is_some_and(|cache| !*cache.frozen.get_mut());
        if !writable {
            let state = buffer(
                runtime.queue.device(),
                524288 * 4,
                MTLResourceOptions::StorageModePrivate,
            )?;
            let blit = command.new_blit_command_encoder();
            if let Some(saved) = &self.cache {
                // The GPU may still be reading the snapshot after its last sibling drops the Arc.
                saved.frozen.store(true, Ordering::Relaxed);
                blit.copy_from_buffer(&saved.buffer, 0, &state, 0, state.length());
            } else {
                blit.fill_buffer(&state, NSRange::new(0, state.length()), 0);
            }
            blit.end_encoding();
            self.cache = Some(Arc::new(Cache {
                buffer: state,
                frozen: AtomicBool::new(false),
            }));
        }
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&runtime.pipeline);
        encoder.set_buffer(0, Some(qkv), 0);
        encoder.set_buffer(1, Some(ba), 0);
        for (slot, values) in [(2, &self.rate[..]), (3, &self.bias[..])] {
            encoder.set_bytes(slot, size_of_val(values) as u64, values.as_ptr().cast());
        }
        encoder.set_buffer(4, Some(&self.cache.as_ref().unwrap().buffer), 0);
        encoder.set_buffer(5, Some(out), 0);
        let count = rows as u32;
        encoder.set_bytes(6, 4, std::ptr::from_ref(&count).cast());
        encoder.dispatch_thread_groups(
            MTLSize::new(GROUPS as u64, 1, 1),
            MTLSize::new(THREADS as u64, 1, 1),
        );
        encoder.end_encoding();
        Ok(())
    }

    /// Post-convolution Q|K|V and raw beta|alpha, packed as 1–16 chronological rows.
    pub fn forward(&mut self, qkv: &[f32], ba: &[f32]) -> Result<Vec<f32>> {
        let rows = qkv.len() / 8192;
        if !(1..=MAX_ROWS).contains(&rows) || qkv.len() != rows * 8192 || ba.len() != rows * 64 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid delta projection lengths",
            ));
        }
        thread_local! {
            static STAGING: RefCell<Option<Staging>> = const { RefCell::new(None) };
        }
        autoreleasepool(|| {
            STAGING.with_borrow_mut(|slot| {
                let queue = &runtime()?.queue;
                if slot.is_none() {
                    let shared = |width| {
                        buffer(
                            queue.device(),
                            MAX_ROWS as u64 * width * 4,
                            MTLResourceOptions::StorageModeShared,
                        )
                    };
                    *slot = Some(Staging {
                        qkv: shared(8192)?,
                        ba: shared(64)?,
                        out: shared(4096)?,
                    });
                }
                let staging = slot.as_ref().unwrap();
                // The thread reuses this staging area only after the previous command completes.
                for (dst, src) in [(&staging.qkv, qkv), (&staging.ba, ba)] {
                    unsafe {
                        dst.contents()
                            .cast::<f32>()
                            .copy_from_nonoverlapping(src.as_ptr(), src.len())
                    };
                }
                let command = queue.new_command_buffer();
                self.encode(command, &staging.qkv, &staging.ba, &staging.out, rows)?;
                command.commit();
                command.wait_until_completed();
                if command.status() != MTLCommandBufferStatus::Completed {
                    return Err(Error::other(
                        "Metal delta command failed; discard this session",
                    ));
                }
                Ok(unsafe {
                    std::slice::from_raw_parts(staging.out.contents().cast::<f32>(), rows * 4096)
                }
                .to_vec())
            })
        })
    }
}
