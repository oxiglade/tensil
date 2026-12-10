use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensil::{Conv1d, Device, Error, Input, Outputs, Tensor};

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

// Inkling 2 Mini's short convolutions, written with public `Tensor` operations and checked against
// `Inkling2LoopShortConvolution` and `Inkling2LoopDynamicShortConvolution` in
// huggingface/transformers at 59f21e46ebd7e33e109714702d8143707a1d8e85
// (src/transformers/models/inkling2_loop/modeling_inkling2_loop.py). The reference convolves the
// whole sequence. The graphs run it in chunks, each after the last K - 1 masked inputs of the
// chunks before; `LinearAttentionLayer.update_conv_state` in cache_utils.py carries K. The token
// count is fixed per plan.
const K: usize = 4;
const HEADS: usize = 2;
const HEAD: usize = 3;
const C: usize = HEADS * HEAD;
const SOURCE: usize = 5;
const CHUNKS: [usize; 4] = [5, 2, 1, 1];
const TOKENS: usize = 9;
const HIDDEN: usize = 3;

fn samples(len: usize, salt: u32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
            let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
            ((x >> 20) & 4095) as f32 / 1024. - 2.
        })
        .collect()
}

struct Data {
    x: Vec<f32>,
    source: Vec<f32>,
    // `conv1d.weight` as [C, 1, K].
    weight: Vec<f32>,
    // `static_weight` as [K, C].
    taps: Vec<f32>,
    // `weight_proj.weight` as [HEADS * K, SOURCE].
    proj: Vec<f32>,
}

fn keep(token: usize) -> f32 {
    if token == HIDDEN {
        0.
    } else {
        1.
    }
}

// Both outputs as [TOKENS, C] in f64.
fn reference(data: &Data) -> (Vec<f64>, Vec<f64>) {
    let masked = |t: isize, c: usize| match usize::try_from(t) {
        Ok(t) => f64::from(data.x[t * C + c]) * f64::from(keep(t)),
        Err(_) => 0.,
    };
    let (mut fixed, mut dynamic) = (Vec::new(), Vec::new());
    for t in 0..TOKENS {
        for c in 0..C {
            let x = f64::from(data.x[t * C + c]);
            let conv = (0..K)
                .map(|k| f64::from(data.weight[c * K + k]) * masked((t + k) as isize - 3, c))
                .sum::<f64>();
            fixed.push((conv + x) / ((K + 1) as f64).sqrt());
            let conv = (0..K)
                .map(|lag| {
                    let projected = (0..SOURCE)
                        .map(|i| {
                            f64::from(data.proj[(c / HEAD * K + lag) * SOURCE + i])
                                * f64::from(data.source[t * SOURCE + i])
                        })
                        .sum::<f64>();
                    (f64::from(data.taps[lag * C + c]) + projected)
                        * masked(t as isize - lag as isize, c)
                })
                .sum::<f64>();
            dynamic.push((conv + x) / ((2 * K + 1) as f64).sqrt());
        }
    }
    (fixed, dynamic)
}

fn short_convolutions(device: Device) -> Result<(), Error> {
    let data = Data {
        x: samples(TOKENS * C, 1),
        source: samples(TOKENS * SOURCE, 2),
        weight: samples(C * K, 3),
        taps: samples(K * C, 4),
        proj: samples(HEADS * K * SOURCE, 5),
    };
    let (want_fixed, want_dynamic) = reference(&data);
    let weight = Tensor::constant([C, 1, K], &data.weight)?;
    let proj: Vec<f32> = (0..SOURCE * HEADS * K)
        .map(|i| data.proj[i % (HEADS * K) * SOURCE + i / (HEADS * K)])
        .collect();
    let proj = Tensor::constant([SOURCE, HEADS * K], &proj)?;

    let mut ws = device.workspace()?;
    let mut plans = Vec::new();
    for n in [5, 2, 1] {
        // HF's [batch, tokens, channels]; padding tokens are zeroed for the taps, not the residual.
        let x = Input::new([1, n, C])?;
        let kept = Input::new([1, n, 1])?;
        let state = Input::new([1, C, K - 1])?;
        let context = Tensor::concat(
            &[
                &Tensor::input(&state),
                &Tensor::input(&x)
                    .mul(&Tensor::input(&kept))?
                    .permute([0, 2, 1])?,
            ],
            2,
        )?;
        let conv = context.conv1d(
            &weight,
            Conv1d {
                groups: C,
                ..Default::default()
            },
        )?;
        let y = &conv.permute([0, 2, 1])?.add(&Tensor::input(&x))? * ((K + 1) as f32).powf(-0.5);
        let next = context.narrow(2, n, K - 1)?;
        let mut outputs = Outputs::new();
        let (y, next) = (outputs.request(&y), outputs.request(&next));
        let fixed = (outputs.prepare(&mut ws)?, x, kept, state, y, next);

        // Channel c of the key or value projection is (c / HEAD, c % HEAD); a port owns that view.
        // Tap `lag` reads the token `lag` steps back, so tap 0 is the current token.
        let x = Input::new([n, HEADS, HEAD])?;
        let kept = Input::new([n, 1, 1])?;
        let source = Input::new([n, SOURCE])?;
        let state = Input::new([K - 1, HEADS, HEAD])?;
        let context = Tensor::concat(
            &[
                &Tensor::input(&state),
                &Tensor::input(&x).mul(&Tensor::input(&kept))?,
            ],
            0,
        )?;
        let projected = Tensor::input(&source)
            .matmul(&proj)?
            .reshape([n, HEADS, K])?;
        let mut sum = Tensor::input(&x);
        for lag in 0..K {
            let taps = Tensor::constant([1, HEADS, HEAD], &data.taps[lag * C..][..C])?;
            let window = context.narrow(0, K - 1 - lag, n)?;
            sum = sum.add(
                &window
                    .mul(&projected.narrow(2, lag, 1)?)?
                    .add(&window.mul(&taps)?)?,
            )?;
        }
        let y = &sum * ((2 * K + 1) as f32).powf(-0.5);
        let next = context.narrow(0, n, K - 1)?;
        let mut outputs = Outputs::new();
        let (y, next) = (outputs.request(&y), outputs.request(&next));
        let dynamic = (outputs.prepare(&mut ws)?, x, kept, source, state, y, next);

        let buffers = (
            fixed.1.reserve(device)?,
            fixed.2.reserve(device)?,
            fixed.3.reserve(device)?,
            fixed.4.reserve(device)?,
            fixed.5.reserve(device)?,
            dynamic.1.reserve(device)?,
            dynamic.2.reserve(device)?,
            dynamic.3.reserve(device)?,
            dynamic.4.reserve(device)?,
            dynamic.5.reserve(device)?,
            dynamic.6.reserve(device)?,
        );
        plans.push((n, fixed, dynamic, buffers));
    }

    let mut carried = [vec![0f32; C * (K - 1)], vec![0f32; (K - 1) * C]];
    let before = ALLOCS.get();
    let mut first = 0;
    for n in CHUNKS {
        let (_, fixed, dynamic, b) = plans.iter_mut().find(|plan| plan.0 == n).unwrap();
        b.0.fill([1, n, C], |i| data.x[first * C + i])?;
        b.1.fill([1, n, 1], |i| keep(first + i))?;
        b.2.fill([1, C, K - 1], |i| carried[0][i])?;
        let (plan, x, kept, state, y, next) = fixed;
        plan.run(
            &mut ws,
            [x.bind(&b.0), kept.bind(&b.1), state.bind(&b.2)],
            [y.bind(&mut b.3), next.bind(&mut b.4)],
        )?;
        assert_eq!(b.3.shape(), Some([1, n, C]));
        for (i, (&got, want)) in b.3.read()?.iter().zip(&want_fixed[first * C..]).enumerate() {
            assert!(
                (f64::from(got) - want).abs() < 1e-6,
                "static token {} channel {}: {got} vs {want}",
                first + i / C,
                i % C
            );
        }
        carried[0].copy_from_slice(b.4.read()?);

        b.5.fill([n, HEADS, HEAD], |i| data.x[first * C + i])?;
        b.6.fill([n, 1, 1], |i| keep(first + i))?;
        b.7.fill([n, SOURCE], |i| data.source[first * SOURCE + i])?;
        b.8.fill([K - 1, HEADS, HEAD], |i| carried[1][i])?;
        let (plan, x, kept, source, state, y, next) = dynamic;
        plan.run(
            &mut ws,
            [
                x.bind(&b.5),
                kept.bind(&b.6),
                source.bind(&b.7),
                state.bind(&b.8),
            ],
            [y.bind(&mut b.9), next.bind(&mut b.10)],
        )?;
        assert_eq!(b.9.shape(), Some([n, HEADS, HEAD]));
        for (i, (&got, want)) in
            b.9.read()?
                .iter()
                .zip(&want_dynamic[first * C..])
                .enumerate()
        {
            assert!(
                (f64::from(got) - want).abs() < 1e-6,
                "dynamic token {} channel {}: {got} vs {want}",
                first + i / C,
                i % C
            );
        }
        carried[1].copy_from_slice(b.10.read()?);
        first += n;
    }
    assert_eq!(first, TOKENS);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_short_convolutions() -> Result<(), Error> {
    short_convolutions(Device::Scalar)?;
    #[cfg(tensil_metal)]
    short_convolutions(Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_short_convolutions() -> Result<(), Error> {
    short_convolutions(Device::Cuda)
}
