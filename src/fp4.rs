use super::{Error, Result};

const E2M1: [f32; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];

pub(super) struct Blocks<const BYTES: usize> {
    pub(super) groups: usize,
    pub(super) outputs: usize,
    pub(super) codes: Vec<u8>,
    pub(super) scales: Vec<u8>,
}

impl<const BYTES: usize> Blocks<BYTES> {
    fn new([outputs, inputs]: [usize; 2], codes: Vec<u8>, scales: Vec<u8>) -> Result<Self> {
        let width = 2 * BYTES;
        let groups = inputs / width;
        if outputs == 0
            || groups == 0
            || inputs % width != 0
            || groups.checked_mul(outputs) != Some(scales.len())
            || scales.len().checked_mul(BYTES) != Some(codes.len())
        {
            return Err(Error::Invalid("invalid FP4 payload dimensions"));
        }
        Ok(Self {
            groups,
            outputs,
            codes,
            scales,
        })
    }

    pub(super) fn widths(&self) -> (usize, usize) {
        (self.groups * (2 * BYTES), self.outputs)
    }

    fn decode_row(&self, row: usize, out: &mut [f32], scale: impl Fn(u8) -> f32) {
        let first = row * self.groups;
        for (g, dst) in out.chunks_exact_mut(2 * BYTES).enumerate() {
            let scale = scale(self.scales[first + g]);
            for (&pair, x) in self.codes[(first + g) * BYTES..]
                .iter()
                .zip(dst.as_chunks_mut::<2>().0)
            {
                *x = [
                    E2M1[(pair & 15) as usize] * scale,
                    E2M1[(pair >> 4) as usize] * scale,
                ];
            }
        }
    }

    fn project(&self, input: &[f32], out: &mut [f32], scale: impl Fn(u8) -> f32) {
        let blocks = input.as_chunks::<2>().0.as_chunks::<BYTES>().0;
        for ((row, scales), y) in self
            .codes
            .chunks_exact(self.groups * BYTES)
            .zip(self.scales.chunks_exact(self.groups))
            .zip(out)
        {
            let mut sum = 0.;
            for ((block, &e), x) in row.as_chunks::<BYTES>().0.iter().zip(scales).zip(blocks) {
                let scale = scale(e);
                for (&pair, lanes) in block.iter().zip(x) {
                    sum += (E2M1[(pair & 15) as usize] * scale) * lanes[0];
                    sum += (E2M1[(pair >> 4) as usize] * scale) * lanes[1];
                }
            }
            *y = sum;
        }
    }
}

pub struct MxFp4(pub(super) Blocks<16>);

impl MxFp4 {
    /// Row-major E2M1 codes, low nibble first, and one UE8M0 scale per 32 inputs.
    pub fn from_parts(shape: [usize; 2], codes: Vec<u8>, scales: Vec<u8>) -> Result<Self> {
        let blocks = Blocks::new(shape, codes, scales)?;
        if blocks.scales.contains(&255) {
            return Err(Error::Invalid("nonfinite MXFP4 scale"));
        }
        Ok(Self(blocks))
    }

    fn scale(e: u8) -> f32 {
        f32::from_bits(if e == 0 { 1 << 22 } else { u32::from(e) << 23 })
    }

    pub(super) fn decode_row(&self, row: usize, out: &mut [f32]) {
        self.0.decode_row(row, out, Self::scale);
    }

    pub(super) fn project(&self, input: &[f32], out: &mut [f32]) {
        self.0.project(input, out, Self::scale);
    }
}

pub struct NvFp4 {
    pub(super) blocks: Blocks<8>,
    tensor_scale: f32,
}

impl NvFp4 {
    /// ModelOpt row-major weights, low nibble first. `scales` holds one nonnegative
    /// E4M3FN byte per 16 inputs. `tensor_scale` multiplies these scales during decode.
    pub fn from_parts(
        shape: [usize; 2],
        codes: Vec<u8>,
        scales: Vec<u8>,
        tensor_scale: f32,
    ) -> Result<Self> {
        let blocks = Blocks::new(shape, codes, scales)?;
        if !tensor_scale.is_finite() || tensor_scale < 0. || blocks.scales.iter().any(|&s| s > 0x7e)
        {
            return Err(Error::Invalid("invalid NVFP4 scale"));
        }
        Ok(Self {
            blocks,
            tensor_scale,
        })
    }

    #[cfg(any(tensil_cuda, tensil_metal))]
    pub(super) fn scale_table(&self) -> [f32; 128] {
        let mut scales = [0.; 128];
        for (s, scale) in scales[..0x7f].iter_mut().enumerate() {
            *scale = self.combined_scale(s as u8);
        }
        scales
    }

    fn combined_scale(&self, s: u8) -> f32 {
        let exp = u32::from(s >> 3);
        let frac = u32::from(s & 7);
        let block = if exp == 0 {
            frac as f32 / 512.
        } else {
            f32::from_bits(((exp + 120) << 23) | (frac << 20))
        };
        block * self.tensor_scale
    }

    pub(super) fn decode_row(&self, row: usize, out: &mut [f32]) {
        self.blocks.decode_row(row, out, |s| self.combined_scale(s));
    }

    pub(super) fn project(&self, input: &[f32], out: &mut [f32]) {
        self.blocks.project(input, out, |s| self.combined_scale(s));
    }
}
