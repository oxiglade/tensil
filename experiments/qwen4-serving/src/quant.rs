use crate::gguf::Model;
use memmap2::Mmap;
use rayon::prelude::*;
use rlx_gguf::iq_grids::{IQ2S_GRID, IQ2XS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
use rlx_gguf::{dequant_typed, GgmlType};
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::unix::fs::FileExt;
use std::path::Path;

#[cfg(target_os = "macos")]
pub(crate) mod dense;
#[cfg(target_os = "macos")]
pub(crate) mod packed;

pub struct Weights {
    pub(crate) model: Model,
    files: [File; 2],
    projections: Mmap,
    #[cfg(target_os = "macos")]
    pub gpu: Option<std::sync::Mutex<packed::GateUp>>,
    #[cfg(target_os = "macos")]
    pub graph: Option<std::sync::Mutex<crate::prefix::graph::Graph>>,
    #[cfg(target_os = "macos")]
    pub capacity: usize,
}

// rlx-gguf's IQ decoders allocate a new vector on every call.
fn iq_block(kind: GgmlType, b: &[u8], row: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    for (i, dst) in row.chunks_exact_mut(8).enumerate() {
        let group = i / 4;
        let (grid, signs, scale) = match kind {
            GgmlType::IQ3XXS => {
                let p = 66 + group * 4;
                let aux = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
                let signs = KSIGNS_IQ2XS[((aux >> (7 * (i % 4))) & 127) as usize];
                let lo = IQ3XXS_GRID[b[2 + 2 * i] as usize];
                let hi = IQ3XXS_GRID[b[3 + 2 * i] as usize];
                (
                    lo as u64 | (hi as u64) << 32,
                    signs,
                    d * (0.5 + (aux >> 28) as f32) * 0.5,
                )
            }
            _ => {
                let scales = b[b.len() - 8 + group];
                let scale = d * (0.5 + ((scales >> (4 * (i / 2 % 2))) & 15) as f32) * 0.25;
                if kind == GgmlType::IQ2XS {
                    let q = u16::from_le_bytes([b[2 + 2 * i], b[3 + 2 * i]]) as usize;
                    (IQ2XS_GRID[q & 511], KSIGNS_IQ2XS[q >> 9], scale)
                } else {
                    let hi = (b[66 + group] >> (2 * (i % 4))) & 3;
                    (
                        IQ2S_GRID[b[2 + i] as usize | (hi as usize) << 8],
                        b[34 + i],
                        scale,
                    )
                }
            }
        };
        for (j, value) in grid.to_le_bytes().into_iter().enumerate() {
            let sign = if signs & (1 << j) == 0 { 1. } else { -1. };
            dst[j] = scale * value as i8 as f32 * sign;
        }
    }
}

fn decode_row(kind: GgmlType, packed: &[u8], row: &mut [f32]) -> io::Result<()> {
    use GgmlType::*;
    match kind {
        F32 => {
            for (v, b) in row.iter_mut().zip(packed.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*b);
            }
        }
        BF16 => {
            for (v, b) in row.iter_mut().zip(packed.as_chunks::<2>().0) {
                *v = half::bf16::from_le_bytes(*b).to_f32();
            }
        }
        Q8_0 => {
            for (b, dst) in packed.chunks_exact(34).zip(row.chunks_exact_mut(32)) {
                rlx_gguf::dequant_q8_0_block(b, dst);
            }
        }
        Q4K | Q5K | Q6K | IQ2XS | IQ2S | IQ3XXS => {
            let blocks = row.as_chunks_mut::<256>().0;
            let size = packed.len() / blocks.len();
            for (b, dst) in packed.chunks_exact(size).zip(blocks) {
                match kind {
                    Q4K => rlx_gguf::dequant_q4_k_block(b, dst),
                    Q5K => rlx_gguf::dequant_q5_k_block(b, dst),
                    Q6K => rlx_gguf::dequant_q6_k_block(b, dst),
                    _ => iq_block(kind, b, dst),
                }
            }
        }
        _ => row
            .copy_from_slice(&dequant_typed(kind, packed, row.len(), "row").map_err(Error::other)?),
    }
    Ok(())
}

impl Weights {
    /// Keep both shards immutable while the model is open.
    pub fn open(paths: [&Path; 2]) -> io::Result<Self> {
        let files = [File::open(paths[0])?, File::open(paths[1])?];
        Ok(Self {
            model: Model::read(&files)?,
            // SAFETY: the verified shard stays immutable. The large PLE table on shard two
            // uses positional reads so one token touches only its sixteen rows.
            projections: unsafe { Mmap::map(&files[0])? },
            files,
            #[cfg(target_os = "macos")]
            gpu: None,
            #[cfg(target_os = "macos")]
            graph: None,
            #[cfg(target_os = "macos")]
            capacity: 0,
        })
    }

    pub fn with_metal(self, capacity: usize, scheduled: bool) -> io::Result<Self> {
        if !(1..=262_144).contains(&capacity) {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid Metal context"));
        }
        #[cfg(target_os = "macos")]
        {
            let packed = packed::GateUp::prepare(&self)?;
            let graph = scheduled
                .then(|| crate::prefix::graph::Graph::new(&self, packed.queue().device()))
                .transpose()?
                .map(std::sync::Mutex::new);
            Ok(Self {
                gpu: Some(std::sync::Mutex::new(packed)),
                graph,
                capacity,
                ..self
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = scheduled;
            Err(Error::new(ErrorKind::Unsupported, "Metal requires macOS"))
        }
    }

    pub(crate) fn rows(&self, name: &str, first: usize, count: usize) -> io::Result<Vec<f32>> {
        let t = self
            .model
            .tensors
            .get(name)
            .ok_or_else(|| Error::new(ErrorKind::NotFound, name.to_owned()))?;
        let rows = t.bytes as usize / t.row_bytes;
        if first > rows || count > rows - first {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("rows outside {name}"),
            ));
        }
        let mut bytes = vec![0; count * t.row_bytes];
        self.files[t.shard].read_exact_at(&mut bytes, t.offset + (first * t.row_bytes) as u64)?;
        dequant_typed(t.kind, &bytes, count * t.shape[0] as usize, name).map_err(Error::other)
    }

    pub(crate) fn tensor(&self, layer: usize, key: &str) -> io::Result<Vec<f32>> {
        let name = format!("blk.{layer}.{key}");
        self.read_tensor(&name)
    }

    pub(crate) fn read_tensor(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self
            .model
            .tensors
            .get(name)
            .ok_or_else(|| Error::new(ErrorKind::NotFound, name.to_owned()))?;
        self.rows(name, 0, t.bytes as usize / t.row_bytes)
    }

    pub(crate) fn project(&self, layer: usize, key: &str, x: &[f32]) -> io::Result<Vec<f32>> {
        self.expert(layer, key, 0, x)
    }

    pub(crate) fn project_batch(
        &self,
        layer: usize,
        key: &str,
        inputs: &[&[f32]],
    ) -> io::Result<Vec<Vec<f32>>> {
        #[cfg(target_os = "macos")]
        if let (Some(gpu), "attn_qkv_gate.weight") = (&self.gpu, key) {
            return gpu.lock().unwrap().qkvz_batch(layer, inputs);
        }
        self.multiply_batch(&format!("blk.{layer}.{key}"), inputs)
    }

    pub(crate) fn multiply_batch(
        &self,
        name: &str,
        inputs: &[&[f32]],
    ) -> io::Result<Vec<Vec<f32>>> {
        let values = self.multiply_rows(name, 0, inputs)?;
        if inputs.len() == 1 {
            return Ok(vec![values]);
        }
        Ok((0..inputs.len())
            .map(|i| values[i..].iter().step_by(inputs.len()).copied().collect())
            .collect())
    }

    pub(crate) fn expert(
        &self,
        layer: usize,
        key: &str,
        index: usize,
        x: &[f32],
    ) -> io::Result<Vec<f32>> {
        let name = format!("blk.{layer}.{key}");
        self.multiply(&name, index, x)
    }

    pub(crate) fn multiply(&self, name: &str, index: usize, x: &[f32]) -> io::Result<Vec<f32>> {
        self.multiply_rows(name, index, &[x])
    }

    fn multiply_rows(&self, name: &str, index: usize, inputs: &[&[f32]]) -> io::Result<Vec<f32>> {
        let t = self
            .model
            .tensors
            .get(name)
            .ok_or_else(|| Error::new(ErrorKind::NotFound, name.to_owned()))?;
        if t.shard != 0
            || inputs.iter().any(|x| t.shape[0] as usize != x.len())
            || index >= t.shape.get(2).copied().unwrap_or(1) as usize
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("invalid projection {name}: {:?}", t.shape),
            ));
        }
        let n = t.shape.get(1).copied().unwrap_or(1) as usize;
        let bytes = n * t.row_bytes;
        let start = t.offset as usize + index * bytes;
        let packed = &self.projections[start..start + bytes];
        let width = t.shape[0] as usize;
        let tile = 32_768 / width;
        let mut out = vec![0.; n * inputs.len()];
        out.par_chunks_mut(tile * inputs.len())
            .zip(packed.par_chunks(tile * t.row_bytes))
            .try_for_each(|(scores, bytes)| {
                let mut scratch = [0.; 8192];
                let row = &mut scratch[..width];
                for (dst, packed) in scores
                    .chunks_mut(inputs.len())
                    .zip(bytes.chunks_exact(t.row_bytes))
                {
                    decode_row(t.kind, packed, row)?;
                    for (score, x) in dst.iter_mut().zip(inputs) {
                        *score = tensil::dot(row, x).unwrap();
                    }
                }
                Ok::<_, io::Error>(())
            })?;
        Ok(out)
    }
}

#[test]
fn iq_rows_match_gguf() {
    for kind in [GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS] {
        let mut bytes = vec![0; rlx_gguf::bytes_for_public(kind, 2048).unwrap()];
        let size = bytes.len() / 8;
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 73 + i / 13) as u8;
        }
        for block in bytes.chunks_exact_mut(size) {
            block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
        }
        let expected = dequant_typed(kind, &bytes, 2048, "test").unwrap();
        let mut row = [0.; 2048];
        decode_row(kind, &bytes, &mut row).unwrap();
        assert_eq!(row.as_slice(), expected);
    }
}

#[test]
#[ignore = "requires both complete UD-IQ2_XS shards"]
fn decode_all_weights() -> io::Result<()> {
    let first = std::env::var_os("QWEN4_FIRST").unwrap();
    let second = std::env::var_os("QWEN4_SECOND").unwrap();
    let w = Weights::open([first.as_ref(), second.as_ref()])?;
    for (name, t) in &w.model.tensors {
        let rows = t.bytes as usize / t.row_bytes;
        let batch = 1_048_576 / t.shape[0] as usize;
        for start in (0..rows).step_by(batch) {
            let values = w.rows(name, start, batch.min(rows - start))?;
            assert!(
                values.iter().all(|v| v.is_finite()),
                "{name} at row {start}"
            );
        }
    }
    Ok(())
}
