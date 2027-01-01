use crate::{block, linear, ple, qsa, Weights};

#[cfg(target_os = "macos")]
pub mod graph;

#[derive(Default)]
pub struct Prefix {
    #[cfg(target_os = "macos")]
    recurrent: graph::Recurrent,
    linear: [[linear::Attention; 3]; 10],
    sparse: [qsa::Attention; 10],
    embedding: ple::Embedding,
}

pub struct Snapshot {
    pub len: usize,
    #[cfg(target_os = "macos")]
    recurrent: graph::Recurrent,
    linear: [[linear::Attention; 3]; 10],
    pending: [Vec<f32>; 10],
    embedding: ple::Embedding,
}

impl Prefix {
    pub const BATCH: usize = 16;

    pub fn snapshot(&self, len: usize) -> Snapshot {
        Snapshot {
            len,
            #[cfg(target_os = "macos")]
            recurrent: self.recurrent.clone(),
            linear: self.linear.clone(),
            pending: self.sparse.each_ref().map(qsa::Attention::pending),
            embedding: self.embedding.clone(),
        }
    }

    pub fn restore(&mut self, snapshot: Snapshot) {
        #[cfg(target_os = "macos")]
        {
            self.recurrent = snapshot.recurrent;
        }
        self.linear = snapshot.linear;
        self.embedding = snapshot.embedding;
        for (layer, pending) in self.sparse.iter_mut().zip(snapshot.pending) {
            layer.rewind(snapshot.len, pending);
        }
    }

    pub fn int8() -> Self {
        Self {
            sparse: std::array::from_fn(|_| qsa::Attention::int8()),
            ..Self::default()
        }
    }

    pub fn forward(
        &mut self,
        w: &Weights,
        tokens: &[u32],
        layers: usize,
        mut capture: impl FnMut(usize, &[f32]) -> std::io::Result<()>,
    ) -> std::io::Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(tokens.len());
        for &token in tokens {
            rows.push(w.rows("token_embd.weight", token as usize, 1)?.repeat(4));
        }
        for layer in 0..layers {
            if layer == 1 {
                for (&token, streams) in tokens.iter().zip(&mut rows) {
                    self.embedding.step(w, token, streams)?;
                }
            }
            let mixed = block::mix(w, &format!("blk.{layer}.hc_attn"), &rows)?;
            let inputs: Vec<_> = mixed.iter().map(|m| m.input.as_slice()).collect();
            let outputs = if layer % 4 < 3 {
                self.linear[layer / 4][layer % 4].forward(w, layer, &inputs)?
            } else {
                self.sparse[layer / 4].forward(w, layer, &inputs)?
            };
            for ((streams, m), y) in rows.iter_mut().zip(mixed).zip(outputs) {
                block::inject(streams, &m.gates, &y);
            }
            let mixed = block::mix(w, &format!("blk.{layer}.hc_ffn"), &rows)?;
            let inputs: Vec<_> = mixed.iter().map(|m| m.input.as_slice()).collect();
            let outputs = block::moe(w, layer, &inputs)?;
            for ((streams, m), y) in rows.iter_mut().zip(mixed).zip(outputs) {
                block::inject(streams, &m.gates, &y);
                capture(layer, streams)?;
            }
        }
        Ok(rows.pop().unwrap())
    }

    pub fn prefill(
        &mut self,
        w: &Weights,
        tokens: &[u32],
        mut check: impl FnMut() -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        #[cfg(target_os = "macos")]
        if let Some(graph) = &w.graph {
            graph.lock().unwrap().run(self, w, tokens, false, check)?;
            return Ok(());
        }
        self.forward(w, tokens, 40, |_, _| check())?;
        Ok(())
    }

    pub fn logits(&mut self, w: &Weights, tokens: &[u32]) -> std::io::Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(graph) = &w.graph {
            let (last, prompt) = tokens.split_last().unwrap();
            for batch in prompt.chunks(Self::BATCH) {
                self.prefill(w, batch, || Ok(()))?;
            }
            return graph
                .lock()
                .unwrap()
                .run(self, w, &[*last], true, || Ok(()));
        }
        let mut last = Vec::new();
        for batch in tokens.chunks(Self::BATCH) {
            last = self.forward(w, batch, 40, |_, _| Ok(()))?;
        }
        let hidden = block::mix(w, "output_hc", &[last])?.pop().unwrap().input;
        #[cfg(target_os = "macos")]
        if let Some(gpu) = &w.gpu {
            return gpu.lock().unwrap().logits(&hidden);
        }
        w.multiply("output.weight", 0, &hidden)
    }
}
