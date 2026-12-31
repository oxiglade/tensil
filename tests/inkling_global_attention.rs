// Inkling 2 Mini's global attention layer after its projections, written with public `Tensor`
// operations as one prepared plan whose query and key counts are both dynamic. Each step appends its
// keys and values to caller-owned buffers in the same plan. Checked against the global layers of
// `Inkling2LoopFullAttention` in huggingface/transformers at 59f21e46ebd7e33e109714702d8143707a1d8e85
// (src/transformers/models/inkling2_loop/modeling_inkling2_loop.py): no window, a causal mask,
// queries and relative states scaled by a per-query tau after their clips, a relative bias that is
// zero beyond the table, and a sink logit.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensil::{Device, Dim, Error, Input, Outputs, Tensor};

struct Count;
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
#[global_allocator]
static ALLOCATOR: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const KV: usize = 2;
const REP: usize = 3;
const HEADS: usize = KV * REP;
const D: usize = 4;
const D_REL: usize = 3;
// Global layers use 1024; distances here reach 9, so 4 leaves a zero region.
const EXTENT: usize = 4;
const QK_CLIP: f32 = 2.2;
const REL_CLIP: f32 = 1.5;
const EPS: f32 = 1e-6;
const POS0: usize = 20_000;
// Queries per step: prefill 5, three decodes, a chunk of 2.
const STEPS: [usize; 5] = [5, 1, 1, 1, 2];
const MAX_Q: usize = 5;
const MAX_K: usize = 10;

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn samples(len: usize, salt: u32) -> Vec<f32> {
    (0..len).map(|i| sample(i, salt)).collect()
}

fn tau(pos: usize) -> f64 {
    1. + 0.1 * ((pos as f64 + 1.) / 8192.).max(1.).ln()
}

// One step's per-query inputs. Keys and values for the whole sequence are rows [pos][KV * D].
struct Step {
    queries: usize,
    start: usize,
    q: Vec<f32>,
    r: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    tau: Vec<f32>,
}

struct Weights {
    q_scale: Vec<f32>,
    r_scale: Vec<f32>,
    table: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

// Probabilities [KV, REP, Q, K] and gated outputs [KV, REP, Q, D] in f64, plus clip counts.
fn reference(w: &Weights, s: &Step) -> (Vec<f64>, Vec<f64>, usize, usize, usize) {
    let (queries, keys) = (s.queries, s.start + s.queries);
    let clipped = |x: &[f64], threshold: f32| -> Vec<f64> {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let factor = (f64::from(threshold) / (norm + 1e-6)).min(1.);
        x.iter().map(|v| v * factor).collect()
    };
    let (mut probabilities, mut outputs) = (Vec::new(), Vec::new());
    let (mut shortened, mut kept, mut outside) = (0, 0, 0);
    for head in 0..HEADS {
        let group = head / REP;
        for i in 0..queries {
            let at = head * queries + i;
            let t = tau(POS0 + s.start + i);
            let scaled = |x: &[f32], scale: &[f32], width: usize| -> Vec<f64> {
                (0..width)
                    .map(|d| f64::from(x[at * width + d]) * f64::from(scale[head * width + d]))
                    .collect()
            };
            let raw = scaled(&s.q, &w.q_scale, D);
            let q = clipped(&raw, QK_CLIP);
            if q == raw {
                kept += 1;
            } else {
                shortened += 1;
            }
            let q: Vec<f64> = q.iter().map(|v| v * t).collect();
            let r: Vec<f64> = clipped(&scaled(&s.r, &w.r_scale, D_REL), REL_CLIP)
                .iter()
                .map(|v| v * t)
                .collect();
            let mut logits: Vec<f64> = (0..keys)
                .map(|j| {
                    let back = (keys - queries + i) as isize - j as isize;
                    if back < 0 {
                        return f64::NEG_INFINITY;
                    }
                    let row = &w.k[(j * KV + group) * D..][..D];
                    let key = clipped(
                        &row.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                        QK_CLIP,
                    );
                    let score = q.iter().zip(&key).map(|(a, b)| a * b).sum::<f64>();
                    let bias = if (back as usize) < EXTENT {
                        (0..D_REL)
                            .map(|c| r[c] * f64::from(w.table[c * EXTENT + back as usize]))
                            .sum::<f64>()
                    } else {
                        outside += 1;
                        0.
                    };
                    score * (D as f64).powf(-0.5) + bias
                })
                .collect();
            logits.push(f64::from(s.sink[at]));
            let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total = logits.iter().map(|l| (l - peak).exp()).sum::<f64>();
            let p: Vec<f64> = logits[..keys]
                .iter()
                .map(|l| (l - peak).exp() / total)
                .collect();
            for d in 0..D {
                let mixed = (0..keys)
                    .map(|j| {
                        let row = &w.v[(j * KV + group) * D..][..D];
                        let mean =
                            row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / D as f64;
                        p[j] * f64::from(row[d]) / (mean + f64::from(EPS)).sqrt()
                    })
                    .sum::<f64>();
                let gate = 1. / (1. + (-f64::from(s.gate[at * D + d])).exp());
                outputs.push(mixed * gate);
            }
            probabilities.extend(p);
        }
    }
    (probabilities, outputs, shortened, kept, outside)
}

fn global_attention(device: Device) -> Result<(), Error> {
    let w = Weights {
        q_scale: samples(HEADS * D, 7).iter().map(|v| 1. + v / 4.).collect(),
        r_scale: samples(HEADS * D_REL, 8)
            .iter()
            .map(|v| 1. + v / 4.)
            .collect(),
        table: samples(D_REL * EXTENT, 9),
        k: samples(MAX_K * KV * D, 3),
        v: samples(MAX_K * KV * D, 4),
    };
    let mut start = 0;
    let steps: Vec<Step> = STEPS
        .iter()
        .enumerate()
        .map(|(n, &queries)| {
            let salt = 100 * (n as u32 + 1);
            let s = Step {
                queries,
                start,
                q: samples(HEADS * queries * D, salt + 1),
                r: samples(HEADS * queries * D_REL, salt + 2),
                sink: samples(HEADS * queries, salt + 5),
                gate: samples(HEADS * queries * D, salt + 6),
                tau: (0..queries).map(|i| tau(POS0 + start + i) as f32).collect(),
            };
            start += queries;
            s
        })
        .collect();
    assert!(steps.iter().all(|s| s.tau.iter().all(|&t| t > 1.05)));
    let wants: Vec<_> = steps.iter().map(|s| reference(&w, s)).collect();
    let (shortened, kept, outside) = wants
        .iter()
        .fold((0, 0, 0), |a, b| (a.0 + b.2, a.1 + b.3, a.2 + b.4));
    assert!(
        shortened > 0 && kept > 0,
        "{shortened} clipped, {kept} kept"
    );
    assert!(outside > 0, "no distance beyond the bias table");

    let qn = Dim::dynamic(1..=MAX_Q)?;
    let kn = Dim::dynamic(1..=MAX_K)?;
    let q = Input::new((KV, REP, qn, D))?;
    let r = Input::new((KV, REP, qn, D_REL))?;
    let t = Input::new((qn, 1))?;
    let k_new = Input::new((qn, KV * D))?;
    let v_new = Input::new((qn, KV * D))?;
    let sink = Input::new((KV, REP, qn, 1))?;
    let gate = Input::new((KV, REP, qn, D))?;
    let q_scale = Tensor::constant([KV, REP, 1, D], &w.q_scale)?;
    let r_scale = Tensor::constant([KV, REP, 1, D_REL], &w.r_scale)?;
    let table = Tensor::constant([D_REL, EXTENT], &w.table)?;

    let mut outputs = Outputs::new();
    let (k_live, k_cache) = Tensor::input(&k_new).append_rows(kn, &mut outputs)?;
    let (v_live, v_cache) = Tensor::input(&v_new).append_rows(kn, &mut outputs)?;
    // [K, KV * D] rows -> [KV, 1, K, D].
    let heads = |rows: &Tensor<2>| -> Result<Tensor<4>, Error> {
        rows.reshape((kn, KV, 1, D))?.permute([1, 2, 0, 3])
    };
    let scale = |x: Tensor<4>| -> Result<Tensor<4>, Error> { x.mul(&Tensor::input(&t)) };
    let qt = scale(
        Tensor::input(&q)
            .mul(&q_scale)?
            .clip_norm(3, QK_CLIP, EPS)?,
    )?;
    let kt = heads(&k_live)?
        .clip_norm(3, QK_CLIP, EPS)?
        .permute([0, 1, 3, 2])?;
    let vt = heads(&v_live)?.rms_norm(3, EPS)?;
    let bias = scale(
        Tensor::input(&r)
            .mul(&r_scale)?
            .clip_norm(3, REL_CLIP, EPS)?,
    )?
    .matmul(&table)?
    .gather_relative_bias(kn)?;
    let scores = &qt.matmul(&kt)? * (D as f32).powf(-0.5);
    let logits = scores.add(&bias)?.mask_causal()?;
    let p = logits.softmax_sink(3, &Tensor::input(&sink))?;
    let y = p.matmul(&vt)?.mul(&Tensor::input(&gate).sigmoid())?;
    let (p, y) = (outputs.request(&p), outputs.request(&y));
    if device == Device::Scalar {
        // The original placement fits in 3960 bytes. Largest-first needs 4080.
        outputs = outputs.with_scratch_limit(3960);
    }
    let mut exec = outputs.prepare_in(device.workspace()?)?;

    let (mut q, mut r, mut t, mut k, mut v, mut sink, mut gate) = (
        q.reserve(device)?,
        r.reserve(device)?,
        t.reserve(device)?,
        k_new.reserve(device)?,
        v_new.reserve(device)?,
        sink.reserve(device)?,
        gate.reserve(device)?,
    );
    let (mut kc, mut vc) = (k_cache.reserve(device)?, v_cache.reserve(device)?);
    let (mut pb, mut yb) = (p.reserve(device)?, y.reserve(device)?);
    let before = ALLOCS.get();
    for (s, (want_p, want_y, ..)) in steps.iter().zip(&wants) {
        let (queries, keys) = (s.queries, s.start + s.queries);
        q.fill([KV, REP, queries, D], |i| s.q[i])?;
        r.fill([KV, REP, queries, D_REL], |i| s.r[i])?;
        t.fill([queries, 1], |i| s.tau[i])?;
        k.fill([queries, KV * D], |i| w.k[s.start * KV * D + i])?;
        v.fill([queries, KV * D], |i| w.v[s.start * KV * D + i])?;
        sink.fill([KV, REP, queries, 1], |i| s.sink[i])?;
        gate.fill([KV, REP, queries, D], |i| s.gate[i])?;
        exec.run(
            (&gate, &r, &t, &v, &k, &sink, &q),
            [
                p.bind(&mut pb),
                y.bind(&mut yb),
                k_cache.bind(&mut kc),
                v_cache.bind(&mut vc),
            ],
        )?;
        assert_eq!(kc.shape(), Some([keys, KV * D]));
        assert_eq!(pb.shape(), Some([KV, REP, queries, keys]));
        assert_eq!(yb.shape(), Some([KV, REP, queries, D]));
        for (got, want) in [(pb.read()?, want_p), (yb.read()?, want_y)] {
            assert_eq!(got.len(), want.len());
            for (i, (&g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (f64::from(g) - w).abs() <= 1e-6,
                    "{queries} queries, {keys} keys, element {i}: {g} vs {w}"
                );
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn clip_norm_by_column() -> Result<(), Error> {
    let input = Input::new([2, 3])?;
    let x = Tensor::input(&input);
    assert!(x.clip_norm(2, 3., 1.).is_err());
    for bad in [0., -1., f32::INFINITY, f32::NAN] {
        assert!(x.clip_norm(0, bad, 1.).is_err());
        assert!(x.clip_norm(0, 3., bad).is_err());
    }
    let mut outputs = Outputs::new();
    let y = outputs.request(&x.clip_norm(0, 3., 1.)?);
    let mut exec = outputs.prepare_in(Device::Scalar.workspace()?)?;
    let mut data = input.reserve(Device::Scalar)?;
    data.fill([2, 3], |i| [3., 0., -1., 4., 0., 0.][i])?;
    let mut out = y.reserve(Device::Scalar)?;
    exec.run([input.bind(&data)], [y.bind(&mut out)])?;
    assert_eq!(out.read()?, &[1.5, 0., -1., 2., 0., 0.]);
    Ok(())
}

#[test]
fn prepared_global_attention() -> Result<(), Error> {
    global_attention(Device::Scalar)?;
    #[cfg(tensil_metal)]
    global_attention(Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_global_attention() -> Result<(), Error> {
    global_attention(Device::Cuda)
}
