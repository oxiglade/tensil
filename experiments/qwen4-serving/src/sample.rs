use rand::{distr::OpenClosed01, rngs::StdRng, RngExt, SeedableRng};

pub struct Sampler {
    temperature: f32,
    top_p: f32,
    rng: StdRng,
    candidates: Vec<(u32, f64)>,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Result<Self, &'static str> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err("temperature must be finite and nonnegative");
        }
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err("top_p must be in (0, 1]");
        }
        Ok(Self {
            temperature,
            top_p,
            rng: StdRng::seed_from_u64(seed),
            candidates: Vec::new(),
        })
    }

    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, &'static str> {
        if logits.is_empty() || logits.len() - 1 > u32::MAX as usize {
            return Err("invalid vocabulary size");
        }
        let mut best = 0;
        for (i, &logit) in logits.iter().enumerate() {
            if !logit.is_finite() {
                return Err("logits must be finite");
            }
            if logit > logits[best] {
                best = i;
            }
        }
        if self.temperature == 0.0 {
            return Ok(best as u32);
        }

        let candidates = &mut self.candidates;
        candidates.clear();
        let max = f64::from(logits[best]);
        candidates.extend(logits.iter().enumerate().map(|(i, &logit)| {
            let weight = ((f64::from(logit) - max) / f64::from(self.temperature)).exp();
            (i as u32, weight)
        }));
        if self.top_p < 1.0 {
            candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        let mut total = 0.0;
        for (_, weight) in candidates.iter_mut() {
            total += *weight;
            *weight = total;
        }
        let cutoff = total * f64::from(self.top_p);
        let last = candidates.partition_point(|&(_, mass)| mass < cutoff);
        let draw = self.rng.sample::<f64, _>(OpenClosed01) * candidates[last].1;
        let index = candidates.partition_point(|&(_, mass)| mass < draw);
        Ok(candidates[index].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_first_maximum() {
        let mut sampler = Sampler::new(0.0, 1.0, 42).unwrap();
        assert_eq!(sampler.sample(&[-3.0, -1.0, -1.0]), Ok(1));
    }

    #[test]
    fn nucleus_includes_the_token_that_reaches_the_cutoff() {
        let mut sampler = Sampler::new(1.0, 0.5, 42).unwrap();
        let mut seen = [false; 4];
        for _ in 0..64 {
            seen[sampler.sample(&[0.0; 4]).unwrap() as usize] = true;
        }
        assert_eq!(seen, [true, true, false, false]);
    }

    #[test]
    fn full_distribution_skips_underflowed_weights() {
        let mut sampler = Sampler::new(1.0, 1.0, 7).unwrap();
        let mut seen = [false; 3];
        for _ in 0..64 {
            seen[sampler.sample(&[-1000.0, 0.0, 0.0]).unwrap() as usize] = true;
        }
        assert_eq!(seen, [false, true, true]);
    }

    #[test]
    fn seeded_requests_replay_temperature_scaled_draws() {
        let mut a = Sampler::new(2.0, 0.8, 7).unwrap();
        let mut b = Sampler::new(2.0, 0.8, 7).unwrap();
        let mut c = Sampler::new(2.0, 0.8, 8).unwrap();
        let mut differs = false;
        let logits = [998.0, 1000.0, 996.0];
        let mut wins = 0;
        for _ in 0..4096 {
            let id = a.sample(&logits).unwrap();
            assert_eq!(b.sample(&logits), Ok(id));
            differs |= c.sample(&logits).unwrap() != id;
            assert!(id <= 1);
            wins += id;
        }
        assert!(differs);
        // The two retained weights are 1 and exp(-1), so token 1 wins about 73%.
        assert!((2800..3200).contains(&wins));
    }

    #[test]
    fn rejects_invalid_parameters_and_logits() {
        for temperature in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(Sampler::new(temperature, 1.0, 0).is_err());
        }
        for top_p in [0.0, 1.1, f32::NAN] {
            assert!(Sampler::new(1.0, top_p, 0).is_err());
        }
        for temperature in [0.0, 1.0] {
            let mut sampler = Sampler::new(temperature, 1.0, 0).unwrap();
            assert!(sampler.sample(&[]).is_err());
            assert!(sampler.sample(&[0.0, f32::NAN]).is_err());
            assert!(sampler.sample(&[f32::INFINITY]).is_err());
        }
    }
}
