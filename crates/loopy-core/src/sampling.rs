use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0x5EED_1009,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

#[inline]
pub fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    best_id as u32
}

pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
    scratch: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        Self {
            params,
            rng_state: params.seed.max(1),
            scratch: Vec::new(),
        }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.params.is_greedy() || self.params.top_k == 1 {
            return greedy_argmax(logits);
        }

        let inv_temp = 1.0f32 / self.params.temperature;
        self.scratch.clear();
        self.scratch.reserve(logits.len());
        for (i, &l) in logits.iter().enumerate() {
            self.scratch.push((i as u32, l * inv_temp));
        }

        // Top-k filtering via select_nth_unstable_by when enabled and smaller than vocab.
        let k = self.params.top_k;
        if k > 0 && k < self.scratch.len() {
            self.scratch
                .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            self.scratch.truncate(k);
        }

        // Sort descending for numerical stability and top_p / min_p.
        self.scratch.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = self.scratch[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut self.scratch {
            let p = (*v - max_l).exp();
            *v = p;
            sum += p;
        }
        if sum <= 0.0 {
            return self.scratch[0].0;
        }
        let inv_sum = 1.0 / sum;
        for (_, v) in &mut self.scratch {
            *v *= inv_sum;
        }

        // Min-P filtering relative to top probability.
        if self.params.min_p > 0.0 && self.params.min_p < 1.0 {
            let cutoff = self.params.min_p * self.scratch[0].1;
            let keep = self
                .scratch
                .iter()
                .position(|&(_, p)| p < cutoff)
                .unwrap_or(self.scratch.len())
                .max(1);
            self.scratch.truncate(keep);
        }

        // Top-P (nucleus) filtering.
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = self.scratch.len();
            for (idx, &(_, p)) in self.scratch.iter().enumerate() {
                cum += p;
                if cum >= self.params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            self.scratch.truncate(keep.max(1));
        }

        let norm_sum: f32 = self.scratch.iter().map(|&(_, p)| p).sum();
        let target = self.next_f32() * norm_sum;
        let mut acc = 0.0f32;
        for &(tok, p) in &self.scratch {
            acc += p;
            if acc >= target {
                return tok;
            }
        }
        self.scratch[0].0
    }
}
