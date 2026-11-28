use crate::util::Mt19937_64;

#[derive(Clone, Copy, Debug)]
pub struct SamplerParams {
    pub temp: f32, // 0 = greedy
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temp: 1.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DsparkDraw {
    pub k: u32,
    pub pad: u32,
    pub ids: [u32; 64],
    pub probs: [f32; 64],
}

impl Default for DsparkDraw {
    fn default() -> Self {
        Self {
            k: 0,
            pad: 0,
            ids: [0; 64],
            probs: [0.0; 64],
        }
    }
}

pub struct Sampler {
    p: SamplerParams,
    rng: Mt19937_64,
    cand: Vec<(f32, i32)>,
}

fn argmax(logits: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

impl Sampler {
    pub fn new(p: SamplerParams) -> Self {
        let rng = Mt19937_64::from_seed_or_entropy(p.seed);
        Self {
            p,
            rng,
            cand: Vec::new(),
        }
    }

    #[inline]
    pub fn temp(&self) -> f32 {
        self.p.temp
    }

    #[inline]
    pub fn next_uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }

    fn build_dist(&mut self, logits: &[f32]) {
        let n = logits.len();
        let k = if self.p.top_k > 0 {
            (self.p.top_k as usize).min(n)
        } else {
            n
        };
        self.cand.clear();
        self.cand.reserve(n);
        for (i, &v) in logits.iter().enumerate() {
            self.cand.push((v, i as i32));
        }
        if k < n {
            self.cand.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            self.cand.truncate(k);
        }
        self.cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mx = self.cand[0].0;
        let mut sum = 0.0f64;
        for c in &mut self.cand {
            c.0 = ((c.0 - mx) / self.p.temp).exp();
            sum += c.0 as f64;
        }
        for c in &mut self.cand {
            c.0 = (c.0 as f64 / sum) as f32;
        }
        let mut keep = self.cand.len();
        let floor = self.p.min_p * self.cand[0].0;
        for (i, c) in self.cand.iter().enumerate().skip(1) {
            if c.0 < floor {
                keep = i;
                break;
            }
        }
        let mut cum = 0.0f64;
        for i in 0..keep {
            cum += self.cand[i].0 as f64;
            if cum >= self.p.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        self.cand.truncate(keep);
        let tot: f64 = self.cand.iter().map(|c| c.0 as f64).sum();
        let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
        for c in &mut self.cand {
            c.0 = (c.0 as f64 * inv) as f32;
        }
    }

    fn draw_cand(&mut self) -> i32 {
        let tot: f64 = self.cand.iter().map(|c| c.0 as f64).sum();
        let mut r = self.rng.next_f64() * tot;
        for &(prob, id) in &self.cand {
            r -= prob as f64;
            if r <= 0.0 {
                return id;
            }
        }
        self.cand.last().map(|c| c.1).unwrap_or(0)
    }

    pub fn sample(&mut self, logits: &[f32]) -> i32 {
        if self.p.temp <= 0.0 {
            return argmax(logits);
        }
        self.build_dist(logits);
        self.draw_cand()
    }

    /// Verify `n_draft` speculative tokens against `target_logits[(n_draft + 1) * n_vocab]`.
    /// `draws`: the drafter's per-position candidate distributions; `None` means deterministic proposals (each draft
    /// token had probability 1), so a token is accepted with probability P(x) and a rejection resamples P without x.
    /// Returns `(n_acc, bonus_tok)`.
    pub fn verify_draft(
        &mut self,
        target_logits: &[f32],
        n_vocab: usize,
        draft_toks: &[i32],
        draws: Option<&[DsparkDraw]>,
    ) -> (usize, i32) {
        let n_draft = draft_toks.len();
        if self.p.temp <= 0.0 {
            for s in 0..n_draft {
                let row = &target_logits[s * n_vocab..(s + 1) * n_vocab];
                let t = argmax(row);
                if t != draft_toks[s] {
                    return (s, t);
                }
            }
            let row = &target_logits[n_draft * n_vocab..(n_draft + 1) * n_vocab];
            return (n_draft, argmax(row));
        }

        let q_prob = |d: &DsparkDraw, tok: i32| -> f32 {
            let k = (d.k as usize).min(64);
            for i in 0..k {
                if d.ids[i] as i32 == tok {
                    return d.probs[i];
                }
            }
            0.0
        };

        for s in 0..n_draft {
            let row = &target_logits[s * n_vocab..(s + 1) * n_vocab];
            self.build_dist(row);
            let x = draft_toks[s];
            let px = self
                .cand
                .iter()
                .find(|&&(_, id)| id == x)
                .map(|&(p, _)| p)
                .unwrap_or(0.0);
            let qx = draws.map(|ds| q_prob(&ds[s], x)).unwrap_or(1.0);
            if px > 0.0 && qx > 0.0 {
                let alpha = (px as f64 / qx as f64).min(1.0);
                if (self.next_uniform() as f64) < alpha {
                    continue;
                }
            }
            // Rejected: sample from normalized residual max(0, P(v) - Q(v))
            let mut sum_r = 0.0f64;
            let mut res = Vec::with_capacity(self.cand.len());
            for &(pv, id) in &self.cand {
                let qv = draws.map(|ds| q_prob(&ds[s], id) as f64).unwrap_or(if id == x { 1.0 } else { 0.0 });
                let rv = (pv as f64 - qv).max(0.0);
                res.push(rv);
                sum_r += rv;
            }
            let bonus = if sum_r > 1e-12 {
                let mut r = self.rng.next_f64() * sum_r;
                let mut chosen = self.cand.last().map(|c| c.1).unwrap_or(0);
                for (j, &rv) in res.iter().enumerate() {
                    r -= rv;
                    if r <= 0.0 {
                        chosen = self.cand[j].1;
                        break;
                    }
                }
                chosen
            } else {
                self.draw_cand()
            };
            return (s, bonus);
        }

        let bonus = self.sample(&target_logits[n_draft * n_vocab..(n_draft + 1) * n_vocab]);
        (n_draft, bonus)
    }
}
