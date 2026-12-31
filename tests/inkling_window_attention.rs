use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensil::{Device, Error, Input, Outputs, Tensor};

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

// Inkling 2 Mini's sliding-window attention after its projections and short convolutions, written
// with public `Tensor` operations and checked against `Inkling2LoopSlidingAttention` in
// huggingface/transformers at 59f21e46ebd7e33e109714702d8143707a1d8e85
// (src/transformers/models/inkling2_loop/modeling_inkling2_loop.py). Query and key counts are fixed
// because `take_along` needs a fixed extent on the key axis.
const KV: usize = 2;
const REP: usize = 3;
const D: usize = 4;
const D_REL: usize = 3;
const WINDOW: usize = 4;
const QK_CLIP: f32 = 2.2;
const REL_CLIP: f32 = 1.5;
const EPS: f32 = 1e-6;

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn samples(len: usize, salt: u32) -> Vec<f32> {
    (0..len).map(|i| sample(i, salt)).collect()
}

fn clip(x: &Tensor<4>, threshold: f32) -> Result<Tensor<4>, Error> {
    let norm = x.square().sum(3)?.sqrt();
    let factor = (&(&norm + 1e-6).reciprocal() * threshold).clamp(f32::NEG_INFINITY, 1.)?;
    x.mul(&factor)
}

struct Data {
    q: Vec<f32>,
    r: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    pad: Vec<f32>,
    q_scale: Vec<f32>,
    r_scale: Vec<f32>,
    table: Vec<f32>,
}

// Probabilities [KV, REP, queries, keys] and gated outputs [KV, REP, queries, D] in f64.
fn reference(data: &Data, queries: usize, keys: usize) -> (Vec<f64>, Vec<f64>) {
    let clipped = |x: &[f64], threshold: f32| -> Vec<f64> {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let factor = (f64::from(threshold) / (norm + 1e-6)).min(1.);
        x.iter().map(|v| v * factor).collect()
    };
    let (mut probabilities, mut outputs) = (Vec::new(), Vec::new());
    let (mut shortened, mut kept) = (0, 0);
    for head in 0..KV * REP {
        let group = head / REP;
        for i in 0..queries {
            let at = head * queries + i;
            let scaled = |x: &[f32], scale: &[f32], width: usize| -> Vec<f64> {
                (0..width)
                    .map(|d| f64::from(x[at * width + d]) * f64::from(scale[head * width + d]))
                    .collect()
            };
            let raw = scaled(&data.q, &data.q_scale, D);
            let q = clipped(&raw, QK_CLIP);
            if q == raw {
                kept += 1;
            } else {
                shortened += 1;
            }
            let r = clipped(&scaled(&data.r, &data.r_scale, D_REL), REL_CLIP);
            let mut logits: Vec<f64> = (0..keys)
                .map(|j| {
                    let back = (keys - queries + i) as isize - j as isize;
                    if !(0..WINDOW as isize).contains(&back) {
                        return f64::NEG_INFINITY;
                    }
                    let row = &data.k[(group * keys + j) * D..][..D];
                    let key = clipped(
                        &row.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                        QK_CLIP,
                    );
                    let score = q.iter().zip(&key).map(|(a, b)| a * b).sum::<f64>();
                    let bias = (0..D_REL)
                        .map(|c| r[c] * f64::from(data.table[c * WINDOW + back as usize]))
                        .sum::<f64>();
                    score * (D as f64).powf(-0.5) + bias + f64::from(data.pad[i * keys + j])
                })
                .collect();
            logits.push(f64::from(data.sink[at]));
            let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total = logits.iter().map(|l| (l - peak).exp()).sum::<f64>();
            let p: Vec<f64> = logits[..keys]
                .iter()
                .map(|l| (l - peak).exp() / total)
                .collect();
            for d in 0..D {
                let mixed = (0..keys)
                    .map(|j| {
                        let row = &data.v[(group * keys + j) * D..][..D];
                        let mean =
                            row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / D as f64;
                        p[j] * f64::from(row[d]) / (mean + f64::from(EPS)).sqrt()
                    })
                    .sum::<f64>();
                let gate = 1. / (1. + (-f64::from(data.gate[at * D + d])).exp());
                outputs.push(mixed * gate);
            }
            probabilities.extend(p);
        }
    }
    assert!(
        shortened > 0 && kept > 0,
        "{shortened} clipped, {kept} kept"
    );
    (probabilities, outputs)
}

fn window_attention(device: Device) -> Result<(), Error> {
    // (queries, keys, masked row): a prefill longer than the window with one query that sees no
    // key, two queries appended to four cached keys, and one query with fewer keys than the window.
    // Each also hides the key before the last query's own.
    for (queries, keys, masked) in [(5, 5, Some(2)), (2, 6, None), (1, 3, None)] {
        let heads = KV * REP;
        let mut data = Data {
            q: samples(heads * queries * D, 1),
            r: samples(heads * queries * D_REL, 2),
            k: samples(KV * keys * D, 3),
            v: samples(KV * keys * D, 4),
            sink: samples(heads * queries, 5),
            gate: samples(heads * queries * D, 6),
            pad: vec![0.; queries * keys],
            q_scale: samples(heads * D, 7).iter().map(|v| 1. + v / 4.).collect(),
            r_scale: samples(heads * D_REL, 8)
                .iter()
                .map(|v| 1. + v / 4.)
                .collect(),
            table: samples(D_REL * WINDOW, 9),
        };
        if let Some(row) = masked {
            data.pad[row * keys..][..keys].fill(f32::NEG_INFINITY);
        }
        data.pad[queries * keys - 2] = f32::NEG_INFINITY;
        let (want_p, want_y) = reference(&data, queries, keys);

        // Head h of the query projection is (h / REP, h % REP); a port owns that view.
        let q = Input::new([KV, REP, queries, D])?;
        let r = Input::new([KV, REP, queries, D_REL])?;
        let k = Input::new([KV, 1, keys, D])?;
        let v = Input::new([KV, 1, keys, D])?;
        let sink = Input::new([KV, REP, queries, 1])?;
        let gate = Input::new([KV, REP, queries, D])?;
        let pad = Input::new([queries, keys])?;
        let q_scale = Tensor::constant([KV, REP, 1, D], &data.q_scale)?;
        let r_scale = Tensor::constant([KV, REP, 1, D_REL], &data.r_scale)?;
        let table = Tensor::constant([D_REL, WINDOW], &data.table)?;
        // Clamped distances gather an arbitrary bias that `mask_window` then removes, so the zero
        // fill is skipped. A full-attention layer needs it.
        let back: Vec<u32> = (0..heads * queries * keys)
            .map(|at| {
                let (i, j) = (at / keys % queries, at % keys);
                (keys - queries + i).saturating_sub(j).min(WINDOW - 1) as u32
            })
            .collect();
        let back = Tensor::constant([KV, REP, queries, keys], &back)?;

        let qt = clip(&Tensor::input(&q).mul(&q_scale)?, QK_CLIP)?;
        let kt = clip(&Tensor::input(&k), QK_CLIP)?.permute([0, 1, 3, 2])?;
        let vt = Tensor::input(&v).rms_norm(3, EPS)?;
        let bias = clip(&Tensor::input(&r).mul(&r_scale)?, REL_CLIP)?
            .matmul(&table)?
            .take_along(3, &back)?;
        let scores = &qt.matmul(&kt)? * (D as f32).powf(-0.5);
        let logits = scores
            .add(&bias)?
            .add(&Tensor::input(&pad))?
            .mask_window(WINDOW)?;
        let p = logits.softmax_sink(3, &Tensor::input(&sink))?;
        let y = p.matmul(&vt)?.mul(&Tensor::input(&gate).sigmoid())?;

        let mut outputs = Outputs::new();
        let (p, y) = (outputs.request(&p), outputs.request(&y));
        let mut exec = outputs.prepare_in(device.workspace()?)?;
        let (mut q, mut r, mut k, mut v, mut sink, mut gate, mut pad) = (
            q.reserve(device)?,
            r.reserve(device)?,
            k.reserve(device)?,
            v.reserve(device)?,
            sink.reserve(device)?,
            gate.reserve(device)?,
            pad.reserve(device)?,
        );
        let (mut pb, mut yb) = (p.reserve(device)?, y.reserve(device)?);
        let before = ALLOCS.get();
        for _ in 0..2 {
            q.fill([KV, REP, queries, D], |i| data.q[i])?;
            r.fill([KV, REP, queries, D_REL], |i| data.r[i])?;
            k.fill([KV, 1, keys, D], |i| data.k[i])?;
            v.fill([KV, 1, keys, D], |i| data.v[i])?;
            sink.fill([KV, REP, queries, 1], |i| data.sink[i])?;
            gate.fill([KV, REP, queries, D], |i| data.gate[i])?;
            pad.fill([queries, keys], |i| data.pad[i])?;
            exec.run(
                (&gate, &r, &v, &k, &sink, &q, &pad),
                [p.bind(&mut pb), y.bind(&mut yb)],
            )?;
            assert_eq!(pb.shape(), Some([KV, REP, queries, keys]));
            assert_eq!(yb.shape(), Some([KV, REP, queries, D]));
            for (i, (&got, want)) in pb.read()?.iter().zip(&want_p).enumerate() {
                let row = i / keys % queries;
                if masked == Some(row) {
                    assert_eq!(got, 0., "{queries}x{keys} masked probability {i}");
                }
                assert!(
                    (f64::from(got) - want).abs() < 1e-6,
                    "{queries}x{keys} probability {i}: {got} vs {want}"
                );
            }
            for (i, (&got, want)) in yb.read()?.iter().zip(&want_y).enumerate() {
                if masked == Some(i / D % queries) {
                    assert_eq!(got, 0., "{queries}x{keys} masked output {i}");
                }
                assert!(
                    (f64::from(got) - want).abs() < 1e-6,
                    "{queries}x{keys} output {i}: {got} vs {want}"
                );
            }
        }
        assert_eq!(ALLOCS.get(), before);
    }
    Ok(())
}

#[test]
fn prepared_window_attention() -> Result<(), Error> {
    window_attention(Device::Scalar)?;
    #[cfg(tensil_metal)]
    window_attention(Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_window_attention() -> Result<(), Error> {
    window_attention(Device::Cuda)
}

fn moving_cache(device: Device) -> Result<(), Error> {
    use tensil::Dim;
    const ROW: usize = KV * D;
    let heads_shape = [WINDOW, KV, 1, D];
    let heads = KV * REP;
    let mut data = Data {
        q: samples(heads * D, 1),
        r: samples(heads * D_REL, 2),
        k: vec![0.; WINDOW * ROW],
        v: vec![0.; WINDOW * ROW],
        sink: samples(heads, 5),
        gate: samples(heads * D, 6),
        pad: vec![0.; WINDOW],
        q_scale: samples(heads * D, 7).iter().map(|v| 1. + v / 4.).collect(),
        r_scale: samples(heads * D_REL, 8)
            .iter()
            .map(|v| 1. + v / 4.)
            .collect(),
        table: samples(D_REL * WINDOW, 9),
    };
    let q = Input::new([KV, REP, 1, D])?;
    let mut outputs = Outputs::new();
    let chunk = [1, KV, 1, D];
    let (ki, vi) = (Input::new(chunk)?, Input::new(chunk)?);
    let cap = Dim::dynamic(WINDOW..=2 * WINDOW)?;
    let (keys, kh) = clip(&Tensor::input(&ki), QK_CLIP)?
        .reshape([1, ROW])?
        .append_rows(cap, &mut outputs)?;
    let (values, vh) = Tensor::input(&vi)
        .rms_norm(3, EPS)?
        .reshape([1, ROW])?
        .append_rows(cap, &mut outputs)?;
    let window = |x: &Tensor<2>, stale| {
        if std::env::var_os(stale).is_some() {
            x.narrow(0, 0, WINDOW)
        } else {
            x.tail(0, WINDOW)
        }
    };
    let pad = Input::new([1, WINDOW])?;
    let qt = clip(
        &Tensor::input(&q).mul(&Tensor::constant([KV, REP, 1, D], &data.q_scale)?)?,
        QK_CLIP,
    )?;
    let r = Tensor::constant([KV, REP, 1, D_REL], &data.r)?
        .mul(&Tensor::constant([KV, REP, 1, D_REL], &data.r_scale)?)?;
    let bias = clip(&r, REL_CLIP)?
        .matmul(&Tensor::constant([D_REL, WINDOW], &data.table)?)?
        .gather_relative_bias(WINDOW)?;
    let scores = &qt.matmul(
        &window(&keys, "PROBE_STALE_K")?
            .reshape(heads_shape)?
            .permute([1, 2, 3, 0])?,
    )? * (D as f32).powf(-0.5);
    let logits = scores
        .add(&bias)?
        .add(&Tensor::input(&pad))?
        .mask_window(WINDOW)?;
    let sink = Tensor::constant([KV, REP, 1, 1], &data.sink)?;
    let peak = logits.max(3)?.maximum(&sink)?;
    let exp = logits.sub(&peak)?.exp();
    let p = exp.div(&exp.sum(3)?.add(&sink.sub(&peak)?.exp())?)?;
    let y = p
        .matmul(
            &window(&values, "PROBE_STALE_V")?
                .reshape(heads_shape)?
                .permute([1, 2, 0, 3])?,
        )?
        .mul(&Tensor::constant([KV, REP, 1, D], &data.gate)?.sigmoid())?;
    let dst = outputs.request(&y);
    let mut exec = outputs.prepare_in(device.workspace()?)?;
    let (mut kb, mut vb) = (kh.reserve(device)?, vh.reserve(device)?);
    let (mut kr, mut vr) = (ki.reserve(device)?, vi.reserve(device)?);
    let mut qb = q.reserve(device)?;
    let mut mb = pad.reserve(device)?;
    let mut out = dst.reserve(device)?;
    let (mut n, mut compactions, mut worst) = (WINDOW - 1, 0, 0.0_f64);
    for b in [&mut kb, &mut vb] {
        b.fill([n, ROW], |_| 0.)?;
    }
    for t in 0..18usize {
        for j in 0..WINDOW {
            let token = (t + j + 1).checked_sub(WINDOW);
            data.pad[j] = if token.is_none() || t == 6 {
                f32::NEG_INFINITY
            } else {
                0.
            };
            for h in 0..KV {
                for d in 0..D {
                    let i = (h * WINDOW + j) * D + d;
                    data.k[i] = token.map_or(0., |s| sample(s * ROW + h * D + d, 3));
                    data.v[i] = token.map_or(0., |s| sample(s * ROW + h * D + d, 4));
                }
            }
        }
        let (_, want) = reference(&data, 1, WINDOW);
        let before = ALLOCS.get();
        if n == 2 * WINDOW {
            for b in [&mut kb, &mut vb] {
                b.retain_last_rows(WINDOW)?;
            }
            n = WINDOW;
            compactions += 1;
        }
        kr.fill(chunk, |i| sample(t * ROW + i, 3))?;
        vr.fill(chunk, |i| sample(t * ROW + i, 4))?;
        n += 1;
        qb.fill([KV, REP, 1, D], |i| data.q[i])?;
        mb.fill([1, WINDOW], |i| data.pad[i])?;
        exec.run(
            (&vr, &mb, &qb, &kr),
            [dst.bind(&mut out), vh.bind(&mut vb), kh.bind(&mut kb)],
        )?;
        for (i, (&a, b)) in out.read()?.iter().zip(&want).enumerate() {
            let err = (a as f64 - b).abs();
            assert!(err < 1e-6, "{device:?} step {t}, word {i}: {a} vs {b}");
            worst = worst.max(err);
        }
        assert_eq!(before, ALLOCS.get());
    }
    eprintln!("{device:?}: 18 windows, {compactions} compactions, max abs error {worst:.3e}");
    Ok(())
}

#[test]
fn retain_overlapping_rows() -> Result<(), Error> {
    let mut cache = Input::<3, u32>::new([5, 2, 2])?.reserve(Device::Scalar)?;
    cache.fill([3, 2, 2], |i| i as u32)?;
    assert!(cache.retain_last_rows(4).is_err());
    cache.retain_last_rows(3)?;
    assert_eq!(cache.read()?, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    cache.retain_last_rows(2)?;
    assert_eq!(cache.shape(), Some([2, 2, 2]));
    assert_eq!(cache.read()?, &[4, 5, 6, 7, 8, 9, 10, 11]);
    cache.retain_last_rows(0)?;
    assert_eq!(cache.shape(), None);
    assert!(cache.retain_last_rows(1).is_err());
    Ok(())
}

#[test]
fn moving_cache_consumer() -> Result<(), Error> {
    #[cfg(not(tensil_metal))]
    moving_cache(Device::Scalar)?;
    #[cfg(tensil_metal)]
    moving_cache(Device::Metal)?;
    Ok(())
}
