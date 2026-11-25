use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use tensil::{rms_norm_into, rope_in_place, topk_into, CausalAttention, Device, TensorView};

const D: usize = 64;
const H: usize = 9 * D;
const KV: usize = 3 * D;
const M: usize = 1536;
const VOCAB: usize = 49152;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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

fn weights(dir: &Path, name: &str, len: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(dir.join(name))?;
    assert_eq!(bytes.len(), 2 * len);
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect())
}

fn matrix(data: &[f32], width: usize) -> TensorView<'_> {
    TensorView::view(data, [data.len() / width, width]).unwrap()
}

fn project(x: TensorView<'_>, w: &[f32], out: &mut [f32]) -> Result<()> {
    x.matmul_into(&matrix(w, x.shape()[1]).transpose(), out)?;
    Ok(())
}

fn norm(x: &[f32], w: &[f32], out: &mut [f32]) -> Result<()> {
    for (row, dst) in x.as_chunks::<H>().0.iter().zip(out.as_chunks_mut::<H>().0) {
        rms_norm_into(row, w, 1e-5, dst)?;
    }
    Ok(())
}

struct Layer {
    norms: [Vec<f32>; 2],
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    attention: CausalAttention,
}

struct Model {
    embed: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<Layer>,
    cs: Vec<[[f32; 2]; D / 2]>,
    x: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    tmp: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    product: Vec<f32>,
}

impl Model {
    fn load(dir: &Path, cap: usize, context: usize) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..30 {
            let w = |name, len| weights(dir, &format!("model.layers.{i}.{name}.weight"), len);
            layers.push(Layer {
                norms: [w("input_layernorm", H)?, w("post_attention_layernorm", H)?],
                q: w("self_attn.q_proj", H * H)?,
                k: w("self_attn.k_proj", KV * H)?,
                v: w("self_attn.v_proj", KV * H)?,
                o: w("self_attn.o_proj", H * H)?,
                gate: w("mlp.gate_proj", M * H)?,
                up: w("mlp.up_proj", M * H)?,
                down: w("mlp.down_proj", H * M)?,
                attention: CausalAttention::prepare(Device::Scalar, [9, 3], D, context, cap, &[])?,
            });
        }
        let cs = (0..context)
            .map(|pos| {
                std::array::from_fn(|i| {
                    let angle = pos as f32 * 100000_f32.powf(-2. * i as f32 / D as f32);
                    let (s, c) = angle.sin_cos();
                    [c, s]
                })
            })
            .collect();
        let zeros = |width| vec![0.; cap * width];
        Ok(Self {
            embed: weights(dir, "model.embed_tokens.weight", VOCAB * H)?,
            norm: weights(dir, "model.norm.weight", H)?,
            layers,
            cs,
            x: zeros(H),
            r: zeros(H),
            z: zeros(H),
            tmp: zeros(H),
            q: zeros(H),
            k: zeros(KV),
            v: zeros(KV),
            gate: zeros(M),
            up: zeros(M),
            product: zeros(M),
        })
    }

    fn run(&mut self, ids: &[u32], logits: &mut [f32]) -> Result<u32> {
        let n = ids.len();
        let x = &mut self.x[..n * H];
        matrix(&self.embed, H).take_into(0, ids, x)?;
        let r = &mut self.r[..n * H];
        let z = &mut self.z[..n * H];
        let tmp = &mut self.tmp[..n * H];
        let q = &mut self.q[..n * H];
        let k = &mut self.k[..n * KV];
        let v = &mut self.v[..n * KV];
        let gate = &mut self.gate[..n * M];
        let up = &mut self.up[..n * M];
        let product = &mut self.product[..n * M];
        for b in &mut self.layers {
            norm(x, &b.norms[0], z)?;
            project(matrix(z, H), &b.q, q)?;
            project(matrix(z, H), &b.k, k)?;
            project(matrix(z, H), &b.v, v)?;
            let pos = b.attention.position();
            for (i, (qh, kh)) in q
                .as_chunks_mut::<H>()
                .0
                .iter_mut()
                .zip(k.as_chunks_mut::<KV>().0)
                .enumerate()
            {
                rope_in_place(qh, &self.cs[pos + i])?;
                rope_in_place(kh, &self.cs[pos + i])?;
            }
            b.attention.run_into(q, k, v, z)?;
            project(matrix(z, H), &b.o, tmp)?;
            matrix(tmp, H).add_into(&matrix(x, H), r)?;
            norm(r, &b.norms[1], z)?;
            project(matrix(z, H), &b.gate, gate)?;
            project(matrix(z, H), &b.up, up)?;
            matrix(gate, M).swiglu_into(&matrix(up, M), product)?;
            project(matrix(product, M), &b.down, tmp)?;
            matrix(r, H).add_into(&matrix(tmp, H), x)?;
        }
        norm(&x[(n - 1) * H..], &self.norm, z)?;
        project(matrix(&z[..H], H), &self.embed, logits)?;
        let mut best = [0];
        topk_into(&logits[..VOCAB], &mut best, &mut [0.])?;
        Ok(best[0])
    }
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .expect("usage: dense-llama FIXTURE");
    let dir = Path::new(&dir);
    let bytes = std::fs::read(dir.join("tokens.u32"))?;
    let prompt: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    assert!(prompt.len() >= 3 && bytes.len() == 4 * prompt.len());
    let mut model = Model::load(dir, prompt.len(), prompt.len() + 3)?;
    let mut logits = vec![f32::NAN; VOCAB + 1];
    for split in [false, true] {
        for layer in &mut model.layers {
            layer.attention.reset();
        }
        let mut next = [0];
        for step in 0..4 {
            let before = ALLOCS.get();
            let ids = if step != 0 {
                &next
            } else if split {
                model.run(&prompt[..2], &mut logits)?;
                &prompt[2..]
            } else {
                prompt.as_slice()
            };
            next[0] = model.run(ids, &mut logits)?;
            assert_eq!(before, ALLOCS.get());
            assert!(logits[VOCAB].is_nan());
            let bytes = std::fs::read(dir.join(format!("logits-{step}.f32")))?;
            assert_eq!(bytes.len(), VOCAB * 4);
            let reference: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            let mut best = [0];
            topk_into(&reference, &mut best, &mut [0.])?;
            assert_eq!(next, best);
            let max = logits
                .iter()
                .zip(reference)
                .map(|(a, b)| {
                    assert!(a.is_finite() && b.is_finite());
                    (a - b).abs()
                })
                .fold(0., f32::max);
            println!(
                "split={split} step={step} id={} max_abs={max:e} rust_allocations=0",
                next[0]
            );
            assert!(max < 1e-3);
        }
    }
    Ok(())
}
