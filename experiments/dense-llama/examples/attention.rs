use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tensil::{Device, Dim, Error, Input, Linear, Outputs, Tensor};

const D: usize = 64;
const KV_HEADS: usize = 3;
const GROUPS: usize = 3;
const KV: usize = KV_HEADS * D;
const H: usize = GROUPS * KV;
const VOCAB: usize = 49152;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Count;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn read<T, const N: usize>(path: PathBuf, decode: impl Fn([u8; N]) -> T) -> Result<Vec<T>> {
    let bytes = std::fs::read(&path).map_err(|e| {
        format!(
            "{}: {e}; generate the fixture with dense-llama/oracle.py",
            path.display()
        )
    })?;
    let (words, rest) = bytes.as_chunks::<N>();
    assert!(rest.is_empty());
    Ok(words.iter().copied().map(decode).collect())
}

fn rotate(
    x: Tensor<2>,
    heads: usize,
    rotation: &Tensor<5>,
) -> std::result::Result<Tensor<2>, Error> {
    let [n, width] = x.dims();
    let halves = x
        .reshape((n, heads, 2, D / 2, 1))?
        .permute([0, 1, 3, 2, 4])?;
    rotation
        .matmul(&halves)?
        .permute([0, 1, 3, 2, 4])?
        .reshape((n, width))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: attention FIXTURE [scalar|metal|cuda]";
    let dir = args.next().ok_or(usage)?;
    let dir = Path::new(&dir);
    let device = match args.next().unwrap_or_else(|| "scalar".into()).to_str() {
        Some("scalar") => Device::Scalar,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Some("metal") => Device::Metal,
        #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64"))]
        Some("cuda") => Device::Cuda,
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let ids = read(dir.join("attention-ids.u32"), u32::from_le_bytes)?;
    let reference = read(dir.join("attention-residual.f32"), f32::from_le_bytes)?;
    assert!(ids.len() >= 4);
    assert_eq!(reference.len(), ids.len() * H);
    let prompt = ids.len() - 1;
    let rows = Dim::dynamic(1..=prompt)?;
    let keys = Dim::dynamic(1..=ids.len())?;
    let token = Input::<1, u32>::new([rows])?;
    let rotor = Input::new((rows, 1, D / 2, 2, 2))?;
    let rotation = Tensor::input(&rotor);
    let linear = |name: &str, shape| -> Result<Linear> {
        Ok(Linear::dense_bf16(
            shape,
            read(dir.join(name), u16::from_le_bytes)?,
        )?)
    };
    let projection = |p: &str, out| {
        linear(
            &format!("model.layers.0.self_attn.{p}_proj.weight"),
            [out, H],
        )
    };
    let gain = read(dir.join("model.layers.0.input_layernorm.weight"), |b| {
        f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
    })?;
    let x = Tensor::input(&token).embedding(&linear("model.embed_tokens.weight", [VOCAB, H])?)?;
    let h = (&x.rms_norm(1, 1e-5)? * &Tensor::constant([H], &gain)?)?;
    let q = rotate(h.project(&projection("q", H)?)?, H / D, &rotation)?
        .reshape((rows, KV_HEADS, GROUPS, D))?
        .permute([1, 2, 0, 3])?;
    let mut outputs = Outputs::new();
    let (k, key) = rotate(h.project(&projection("k", KV)?)?, KV_HEADS, &rotation)?
        .append_rows(keys, &mut outputs)?;
    let (v, value) = h
        .project(&projection("v", KV)?)?
        .append_rows(keys, &mut outputs)?;
    let k = k.reshape((keys, KV_HEADS, 1, D))?.permute([1, 2, 3, 0])?;
    let v = v.reshape((keys, KV_HEADS, 1, D))?.permute([1, 2, 0, 3])?;
    let scores = &q.matmul(&k)? * (D as f32).sqrt().recip();
    let att = scores
        .mask_causal()?
        .softmax(3)?
        .matmul(&v)?
        .permute([2, 0, 1, 3])?
        .reshape((rows, H))?;
    let residual = outputs.request(&(&x + &att.project(&projection("o", H)?)?)?);

    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut tokens, mut rotations) = (token.reserve(device)?, rotor.reserve(device)?);
    let (mut k, mut v, mut out) = (
        key.reserve(device)?,
        value.reserve(device)?,
        residual.reserve(device)?,
    );
    let trig: Vec<_> = (0..keys.max())
        .flat_map(|pos| {
            (0..D / 2).map(move |i| {
                let angle = pos as f64 * 100000_f64.powf(-2. * i as f64 / D as f64);
                let (s, c) = angle.sin_cos();
                [c as f32, -s as f32, s as f32, c as f32]
            })
        })
        .collect();
    let mut saved = [vec![0.; prompt * KV], vec![0.; prompt * KV]];
    for split in [0, 2] {
        k.clear();
        v.clear();
        for (lo, hi, reject) in [
            (0, split, false),
            (split, prompt, false),
            (prompt, ids.len(), true),
            (prompt, ids.len(), false),
        ] {
            let n = hi - lo;
            if n == 0 {
                continue;
            }
            let before = ALLOCS.load(Relaxed);
            if reject {
                for (old, cache) in saved.iter_mut().zip([&mut k, &mut v]) {
                    old.copy_from_slice(cache.read()?);
                }
            }
            tokens.fill([n], |i| if reject { VOCAB as u32 } else { ids[lo + i] })?;
            let pos = k.shape().map_or(0, |[rows, _]| rows);
            if n > keys.max() - pos {
                return Err("batch exceeds cache capacity".into());
            }
            rotations.fill([n, 1, D / 2, 2, 2], |i| trig[pos * (D / 2) + i / 4][i % 4])?;
            let run = plan.run(
                &mut ws,
                (&tokens, &rotations),
                [
                    key.bind(&mut k),
                    value.bind(&mut v),
                    residual.bind(&mut out),
                ],
            );
            if reject {
                assert_eq!(run, Err(Error::Invalid("row index out of bounds")));
                assert!(out.shape().is_none());
                for (old, cache) in saved.iter().zip([&mut k, &mut v]) {
                    assert_eq!(cache.shape(), Some([prompt, KV]));
                    assert!(cache
                        .read()?
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(old.iter().map(|x| x.to_bits())));
                }
                assert_eq!(before, ALLOCS.load(Relaxed));
                continue;
            }
            run?;
            assert_eq!(k.shape(), Some([hi, KV]));
            assert_eq!(v.shape(), Some([hi, KV]));
            assert_eq!(out.shape(), Some([n, H]));
            let max = out
                .read()?
                .iter()
                .zip(&reference[lo * H..hi * H])
                .map(|(a, b)| {
                    assert!(a.is_finite() && b.is_finite());
                    (a - b).abs()
                })
                .fold(0., f32::max);
            assert_eq!(before, ALLOCS.load(Relaxed));
            println!(
                "split={split} pos={pos} rows={n} residual max_abs={max:e} rust_allocations=0"
            );
            assert!(max < 2e-5);
        }
    }
    let before = ALLOCS.load(Relaxed);
    std::hint::black_box(Box::new([0u8; 512]));
    assert!(ALLOCS.load(Relaxed) > before);
    Ok(())
}
