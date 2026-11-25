use super::{Error, Result};

/// Row-scaled, signed two's-complement weights. Each row starts on a byte boundary.
pub struct PackedInt {
    pub(super) inputs: usize,
    pub(super) bits: u8,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

impl PackedInt {
    fn row_bytes(inputs: usize, bits: u8) -> Result<usize> {
        if !(2..=8).contains(&bits) || inputs == 0 {
            return Err(Error::Invalid("invalid integer weight format"));
        }
        Ok(inputs
            .checked_mul(bits as usize)
            .ok_or(Error::Invalid("integer row too large"))?
            .div_ceil(8))
    }

    /// Code k starts at bit k*bits of its row, least-significant bit first. High padding bits are ignored.
    /// A decoded weight is the signed code times the positive, finite FP32 scale for its output row.
    pub fn from_parts(
        [outputs, inputs]: [usize; 2],
        bits: u8,
        codes: Vec<u8>,
        scales: Vec<f32>,
    ) -> Result<Self> {
        let stride = Self::row_bytes(inputs, bits)?;
        if outputs == 0
            || stride.checked_mul(outputs) != Some(codes.len())
            || scales.len() != outputs
        {
            return Err(Error::Invalid("invalid integer weight dimensions"));
        }
        if !scales.iter().all(|&s| s.is_finite() && s > 0.) {
            return Err(Error::Invalid("invalid integer row scale"));
        }
        Ok(Self {
            inputs,
            bits,
            codes,
            scales,
        })
    }

    /// Symmetric per-row quantization into [-qmax, qmax], rounding ties to even.
    /// An all-zero row uses scale 1. The most-negative code remains valid on import.
    pub fn quantize([outputs, inputs]: [usize; 2], bits: u8, values: &[f32]) -> Result<Self> {
        let stride = Self::row_bytes(inputs, bits)?;
        if outputs == 0 || outputs.checked_mul(inputs) != Some(values.len()) {
            return Err(Error::Invalid("invalid integer weight dimensions"));
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(Error::Invalid("nonfinite source weight"));
        }
        let max_code = (1i16 << (bits - 1)) - 1;
        let mut codes = vec![0; stride * outputs];
        let mut scales = Vec::with_capacity(outputs);
        for (row, dst) in values
            .chunks_exact(inputs)
            .zip(codes.chunks_exact_mut(stride))
        {
            let peak = row.iter().fold(0f32, |p, v| p.max(v.abs()));
            let mut scale = if peak == 0. {
                1.
            } else {
                (peak / f32::from(max_code)).max(f32::from_bits(1))
            };
            if (scale * f32::from(max_code)).is_infinite() {
                scale = scale.next_down();
            }
            scales.push(scale);
            for (k, &v) in row.iter().enumerate() {
                let q = (f64::from(v) / f64::from(scale)).round_ties_even() as i16;
                let code = q.clamp(-max_code, max_code) as u16 & ((1 << bits) - 1);
                let bit = k * usize::from(bits);
                let pair = code << (bit % 8);
                dst[bit / 8] |= pair as u8;
                if bit % 8 + usize::from(bits) > 8 {
                    dst[bit / 8 + 1] |= (pair >> 8) as u8;
                }
            }
        }
        Ok(Self {
            inputs,
            bits,
            codes,
            scales,
        })
    }

    pub fn parts(&self) -> (&[u8], &[f32]) {
        (&self.codes, &self.scales)
    }

    fn code(&self, row: &[u8], k: usize) -> i16 {
        let bit = k * usize::from(self.bits);
        let lo = row[bit / 8];
        let hi = row.get(bit / 8 + 1).copied().unwrap_or(0);
        let sign = 1i16 << (self.bits - 1);
        let code = (u16::from_le_bytes([lo, hi]) >> (bit % 8)) as i16 & (2 * sign - 1);
        (code ^ sign) - sign
    }

    pub(super) fn decode_row(&self, index: usize, out: &mut [f32]) {
        let stride = self.codes.len() / self.scales.len();
        let row = &self.codes[index * stride..][..stride];
        for (k, dst) in out.iter_mut().enumerate() {
            *dst = f32::from(self.code(row, k)) * self.scales[index];
        }
    }

    pub(super) fn project(&self, input: &[f32], out: &mut [f32]) {
        if self.bits == 4 {
            let (pairs, tail) = input.as_chunks::<2>();
            for ((row, &scale), y) in self
                .codes
                .chunks_exact(self.inputs.div_ceil(2))
                .zip(&self.scales)
                .zip(out)
            {
                let mut sum = 0.;
                for (&byte, &[x0, x1]) in row.iter().zip(pairs) {
                    let lo = ((byte << 4) as i8) >> 4;
                    let hi = (byte as i8) >> 4;
                    sum += (f32::from(lo) * scale) * x0;
                    sum += (f32::from(hi) * scale) * x1;
                }
                if let [x] = tail {
                    let lo = ((row[pairs.len()] << 4) as i8) >> 4;
                    sum += (f32::from(lo) * scale) * x;
                }
                *y = sum;
            }
            return;
        }
        for ((row, &scale), y) in self
            .codes
            .chunks_exact(self.codes.len() / self.scales.len())
            .zip(&self.scales)
            .zip(out)
        {
            let mut sum = 0.;
            for (k, &x) in input.iter().enumerate() {
                sum += (f32::from(self.code(row, k)) * scale) * x;
            }
            *y = sum;
        }
    }
}
