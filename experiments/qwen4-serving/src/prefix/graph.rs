use super::{block, linear, ple, qsa, Prefix, Weights};
use crate::quant::{dense::Dense, packed::GateUp};
use metal::{Buffer, BufferRef, CommandBufferRef, DeviceRef, MTLResourceOptions};
use qwen4_metal_delta::host::{buffer, MetalDelta};
use std::io::{Error, Result};

#[derive(Clone, Default)]
pub(super) struct Recurrent {
    delta: Vec<MetalDelta>,
    convolution: [linear::metal::History; 30],
    ple: ple::metal::History,
}

struct Sparse {
    ik: Buffer,
    iq: Buffer,
    q: Buffer,
    k: Buffer,
    pending: Buffer,
}

pub struct Graph {
    dense: Dense,
    hc: block::hc::Hc,
    routing: block::routing::Pipelines,
    linear: linear::metal::Pipelines,
    ple: ple::metal::Pipelines,
    prep: qsa::prep::Prep,
    scales: Vec<Buffer>,
    filters: Vec<(Buffer, Buffer)>,
    sparse: Vec<Sparse>,
    streams: Buffer,
    embedding: Buffer,
    gates: Buffer,
    mixed: Buffer,
    output: Buffer,
    logits: Buffer,
    scratch: [Buffer; 6],
}

fn write(buffer: &BufferRef, offset: usize, data: &[f32]) -> Result<()> {
    if offset + data.len() > buffer.length() as usize / 4 {
        return Err(Error::other("short graph buffer"));
    }
    unsafe {
        buffer
            .contents()
            .cast::<f32>()
            .add(offset)
            .copy_from_nonoverlapping(data.as_ptr(), data.len())
    };
    Ok(())
}

impl Graph {
    pub fn new(w: &Weights, device: &DeviceRef) -> Result<Self> {
        let alloc = |n: u64| buffer(device, n * 4, MTLResourceOptions::StorageModeShared);
        let load = |name: &str| -> Result<_> {
            let data = w.read_tensor(name)?;
            let b = alloc(data.len() as u64)?;
            write(&b, 0, &data)?;
            Ok(b)
        };
        let mut scales = Vec::new();
        let mut filters = Vec::new();
        let mut sparse = Vec::new();
        for layer in 0..40 {
            let get = |key: &str| load(&format!("blk.{layer}.{key}.weight"));
            scales.push(get("hc_attn_norm")?);
            scales.push(get("hc_ffn_norm")?);
            if layer % 4 == 3 {
                sparse.push(Sparse {
                    ik: get("indexer.k_norm")?,
                    iq: get("indexer.q_norm")?,
                    q: get("attn_q_norm")?,
                    k: get("attn_k_norm")?,
                    pending: alloc(128)?,
                });
            } else {
                filters.push((get("ssm_conv1d")?, get("ssm_norm")?));
            }
        }
        scales.push(load("output_hc_norm.weight")?);
        let batch = |width: u64| alloc(16 * width);
        Ok(Self {
            dense: Dense::prepare(w, device)?,
            hc: block::hc::Hc::new(device)?,
            routing: block::routing::Pipelines::new(device)?,
            linear: linear::metal::Pipelines::new(device)?,
            ple: ple::metal::Pipelines::new(device, w)?,
            prep: qsa::prep::Prep::new(device)?,
            scales,
            filters,
            sparse,
            streams: batch(8192)?,
            embedding: batch(2048)?,
            gates: batch(4)?,
            mixed: batch(2048)?,
            output: batch(2048)?,
            logits: alloc(248320)?,
            // Serial encoders reuse these slots after each stage consumes its inputs.
            scratch: [
                batch(16384)?,
                batch(8192)?,
                batch(4096)?,
                batch(4096)?,
                batch(512)?,
                batch(512)?,
            ],
        })
    }

    fn mix(&self, cmd: &CommandBufferRef, rows: usize, stage: usize) -> Result<()> {
        let (layer, down, up) = match stage {
            80 => (0, "output_hc_down.weight", "output_hc_up.weight"),
            i if i % 2 == 0 => (i / 2, "hc_attn_down_inject.weight", "hc_attn_up.weight"),
            i => (i / 2, "hc_ffn_down_inject.weight", "hc_ffn_up.weight"),
        };
        let [norm, logits, low, raw, ..] = &self.scratch;
        self.hc
            .normalize(cmd, rows, &self.streams, &self.scales[stage], norm)?;
        self.dense.encode(cmd, layer, down, rows, norm, raw)?;
        self.hc
            .activate(cmd, rows, raw, low, (stage != 80).then_some(&self.gates))?;
        self.dense.encode(cmd, layer, up, rows, low, logits)?;
        self.hc.combine(cmd, rows, norm, logits, &self.mixed)
    }

    fn moe(
        &self,
        cmd: &CommandBufferRef,
        packed: &GateUp,
        layer: usize,
        rows: usize,
    ) -> Result<()> {
        let [experts, shared, ids, weights, gate, up] = &self.scratch;
        let project = |key, y: &Buffer| self.dense.encode(cmd, layer, key, rows, &self.mixed, y);
        project("ffn_gate_inp.weight", shared)?;
        self.routing.route(cmd, rows, shared, ids, weights)?;
        packed.encode_experts(cmd, layer, &self.mixed, ids, experts, rows)?;
        project("ffn_gate_shexp.weight", gate)?;
        project("ffn_up_shexp.weight", up)?;
        self.routing.swiglu(cmd, rows, gate, up)?;
        self.dense
            .encode(cmd, layer, "ffn_down_shexp.weight", rows, gate, shared)?;
        project("ffn_gate_inp_shexp.weight", up)?;
        self.routing
            .combine(cmd, rows, experts, weights, shared, up, &self.output)
    }

    fn linear(
        &self,
        cmd: &CommandBufferRef,
        packed: &GateUp,
        layer: usize,
        rows: usize,
        state: &mut Recurrent,
    ) -> Result<()> {
        let i = layer - layer / 4;
        let (taps, norm) = &self.filters[i];
        let [qkvz, qkv, delta, gated, ba, _] = &self.scratch;
        packed.encode_qkvz(cmd, layer, &self.mixed, qkvz, rows)?;
        self.dense
            .encode(cmd, layer, "ssm_beta_alpha.weight", rows, &self.mixed, ba)?;
        self.linear
            .convolve(cmd, rows, qkvz, taps, &mut state.convolution[i], qkv)?;
        state.delta[i].encode(cmd, qkv, ba, delta, rows)?;
        self.linear.gate(cmd, rows, qkvz, norm, delta, gated)?;
        self.dense
            .encode(cmd, layer, "ssm_out.weight", rows, gated, &self.output)
    }

    fn sparse(
        &self,
        cmd: &CommandBufferRef,
        layer: usize,
        rows: usize,
        state: &mut qsa::Attention,
        capacity: usize,
    ) -> Result<()> {
        let s = &self.sparse[layer / 4];
        let [qg, iq, k, v, sums, pools] = &self.scratch;
        for (key, out) in [
            ("attn_q.weight", qg),
            ("indexer.q_proj.weight", iq),
            ("attn_k.weight", k),
            ("attn_v.weight", v),
            ("indexer.k_proj.weight", sums),
        ] {
            self.dense.encode(cmd, layer, key, rows, &self.mixed, out)?;
        }
        write(&s.pending, 0, &state.pending)?;
        let (gpu, pos) = state.device(capacity)?;
        self.prep.encode(
            cmd,
            *pos,
            rows,
            qsa::prep::Buffers {
                sums,
                iq,
                qg,
                k,
                ik_norm: &s.ik,
                iq_norm: &s.iq,
                q_norm: &s.q,
                k_norm: &s.k,
                pending: &s.pending,
                pools,
            },
        )?;
        let attended = gpu.encode_device(cmd, *pos, rows, iq, pools, qg, k, v)?;
        self.dense.encode(
            cmd,
            layer,
            "attn_output.weight",
            rows,
            attended,
            &self.output,
        )
    }

    /// Discard the prefix on error: encoding can already have advanced its history.
    pub(super) fn run(
        &mut self,
        prefix: &mut Prefix,
        w: &Weights,
        tokens: &[u32],
        head: bool,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let rows = tokens.len();
        if !(1..=16).contains(&rows) || (head && rows != 1) {
            return Err(Error::other("invalid graph batch"));
        }
        let state = &mut prefix.recurrent;
        if state.delta.is_empty() {
            for layer in (0..40).filter(|i| i % 4 != 3) {
                state.delta.push(MetalDelta::from_gguf(
                    w.tensor(layer, "ssm_a")?,
                    w.tensor(layer, "ssm_dt.bias")?,
                )?);
            }
        }
        for (i, &token) in tokens.iter().enumerate() {
            write(
                &self.streams,
                i * 8192,
                &w.rows("token_embd.weight", token as usize, 1)?.repeat(4),
            )?;
            write(
                &self.embedding,
                i * 2048,
                &prefix.embedding.lookup(w, token)?,
            )?;
        }
        let packed = w.gpu.as_ref().unwrap().lock().unwrap();
        objc::rc::autoreleasepool(|| {
            let cmd = packed.queue().new_command_buffer();
            packed.reset_expert_error(cmd);
            for layer in 0..40 {
                check()?;
                if layer == 1 {
                    let [key, value, ..] = &self.scratch;
                    self.dense
                        .encode(cmd, layer, "ple_key.weight", rows, &self.embedding, key)?;
                    self.dense.encode(
                        cmd,
                        layer,
                        "ple_value.weight",
                        rows,
                        &self.embedding,
                        value,
                    )?;
                    self.ple
                        .encode(cmd, rows, &self.streams, key, value, &mut state.ple)?;
                }
                self.mix(cmd, rows, 2 * layer)?;
                if layer % 4 == 3 {
                    self.sparse(cmd, layer, rows, &mut prefix.sparse[layer / 4], w.capacity)?;
                } else {
                    self.linear(cmd, &packed, layer, rows, state)?;
                }
                self.hc
                    .inject(cmd, rows, &self.streams, &self.gates, &self.output)?;
                self.mix(cmd, rows, 2 * layer + 1)?;
                self.moe(cmd, &packed, layer, rows)?;
                self.hc
                    .inject(cmd, rows, &self.streams, &self.gates, &self.output)?;
            }
            if head {
                self.mix(cmd, 1, 80)?;
                packed.encode_logits(cmd, &self.mixed, &self.logits)?;
            }
            cmd.commit();
            cmd.wait_until_completed();
            for (attention, s) in prefix.sparse.iter_mut().zip(&self.sparse) {
                let (gpu, pos) = attention.device(w.capacity)?;
                gpu.finish(cmd)?;
                *pos += rows;
                let partial = *pos % 4 != 0;
                attention.pending.clear();
                if partial {
                    attention.pending.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(s.pending.contents().cast(), 128)
                    });
                }
            }
            packed.check_expert_error()?;
            Ok(if head {
                unsafe { std::slice::from_raw_parts(self.logits.contents().cast(), 248320) }
                    .to_vec()
            } else {
                Vec::new()
            })
        })
    }
}
