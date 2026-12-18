//! Muse Glimmer 1.5 30B. CLI and server use the same target verifier.
pub(crate) mod chat;
mod cli;
mod draft;
mod engine;
pub(crate) mod vision;

use crate::generate::DraftBudget;
use crate::nano::ngram::Ngrams;
use crate::sampler::{Sampler, SamplerParams};
use crate::server::GenStats;
use crate::suffix::SuffixProposer;
use crate::util::now_s;
pub use cli::run;
use engine::{Engine, VOCAB};
use vision::Image;

#[derive(Default)]
struct Options {
    ctx: usize,
    mem: Option<usize>,
    batch: usize,
    rewind: usize,
    mixed: bool,
    draft: usize,
    auto: bool,
    suffix: bool,
    ngram: bool,
    dflash: Option<String>,
    mmproj: Option<String>,
}

pub(crate) struct Session {
    e: Engine,
    tokens: Vec<i32>,
    last: Vec<f32>,
    image_start: Option<usize>,
    // Earliest prefix whose whole sliding window is still in the ring.
    floor: usize,
}

impl Session {
    fn new(e: Engine) -> Self {
        Self {
            e,
            tokens: vec![],
            last: vec![],
            image_start: None,
            floor: 0,
        }
    }
    pub fn context(&self) -> usize {
        self.e.opt.ctx
    }
    pub fn has_vision(&self) -> bool {
        self.e.opt.mmproj.is_some()
    }

    fn commit(&mut self, ids: &[i32], inject: bool) {
        let pos = self.tokens.len();
        if inject {
            self.e.inject(pos, ids.len());
        }
        self.tokens.extend_from_slice(ids);
        // Both rings have an extra batch of slack: even rejected proposals
        // cannot overwrite any key needed at the next committed position.
        self.floor = self.floor.max(self.tokens.len().saturating_sub(self.e.opt.rewind));
    }

    fn prefill(&mut self, ids: &[i32], images: &[Image]) -> usize {
        let image_start = if images.is_empty() {
            None
        } else {
            ids.iter().position(|&id| id == 200092)
        };
        let common = self
            .tokens
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(self.image_start.unwrap_or(usize::MAX))
            .min(image_start.unwrap_or(usize::MAX));
        self.image_start = image_start;
        if common == ids.len() && common == self.tokens.len() {
            return common;
        }
        // A shorter prompt needs one row recomputed to recover its logits.
        let mut start = common.min(ids.len() - 1);
        if start < self.floor {
            start = 0;
            self.floor = 0;
        }
        self.tokens.truncate(start);
        let features = self.e.images(images);
        let mut rows = features.as_slice();
        for chunk in ids[start..].chunks(self.e.opt.batch) {
            let pos = self.tokens.len();
            let end = pos + chunk.len();
            self.e.forward(chunk, pos, usize::from(end == ids.len()), &mut rows);
            self.commit(chunk, end > ids.len().saturating_sub(2048 + self.e.opt.rewind));
        }
        assert!(rows.is_empty());
        self.last.clear();
        self.last.extend_from_slice(self.e.logits(1));
        start
    }

    pub fn generate(
        &mut self,
        ids: &[i32],
        images: &[Image],
        sp: SamplerParams,
        max: usize,
        mut emit: impl FnMut(i32, &[f32]) -> bool,
    ) -> GenStats {
        let start = now_s();
        let cached = self.prefill(ids, images);
        let mut st = GenStats {
            prompt_tokens: ids.len(),
            cached_tokens: cached,
            t_prompt: now_s() - start,
            ..Default::default()
        };
        let max = max.min(self.context() - ids.len());
        if max == 0 {
            return st;
        }
        let mut sampler = Sampler::new(sp);
        let mut anchor = sampler.sample(&self.last);
        let stop = |id| matches!(id, 200001 | 200008);
        if stop(anchor) {
            return st;
        }
        let t0 = now_s();
        st.completion_tokens = 1;
        let more = emit(anchor, &self.last);
        let limit = self.e.opt.draft;
        let neural = self.e.opt.dflash.is_some();
        let mut suffix = (limit > 0 && self.e.opt.suffix).then(|| SuffixProposer::new(limit));
        if let Some(s) = &mut suffix {
            s.extend(ids);
            s.push(anchor);
        }
        let mut grams = (limit > 0 && self.e.opt.ngram).then(|| Ngrams::new(ids, max));
        if let Some(table) = &mut grams {
            table.push(anchor);
        }
        let mut budget = (neural && self.e.opt.auto).then(|| DraftBudget::new(limit));
        let mut cap = limit;
        let mut proposals = Vec::with_capacity(limit);
        let mut batch = [0; 16];
        while more && st.completion_tokens < max {
            let pos = self.tokens.len();
            let room = (max - st.completion_tokens).min(limit);
            proposals.clear();
            if let Some(s) = &suffix {
                if neural {
                    s.propose_copy(room, &mut proposals);
                } else {
                    s.propose(room, &mut proposals);
                }
            }
            let copied = !proposals.is_empty();
            if !copied && let Some(table) = &grams {
                table.propose(room, &mut proposals);
            }
            let drafted = proposals.is_empty() && neural;
            let t = now_s();
            if drafted {
                self.e.propose(anchor, pos, cap.min(room), &mut proposals);
            }
            let n = 1 + proposals.len();
            batch[0] = anchor;
            batch[1..n].copy_from_slice(&proposals);
            self.e.forward(&batch[..n], pos, n, &mut &[][..]);
            let mut keep = 0;
            let mut done = false;
            let mut accepted = 0;
            // Exactly one target draw per token. A mismatch becomes the next
            // anchor, not part of the committed cache, even on cancellation.
            for (i, lg) in self.e.logits(n).chunks_exact(VOCAB).enumerate() {
                keep = i + 1;
                anchor = sampler.sample(lg);
                done = stop(anchor);
                if !done {
                    st.completion_tokens += 1;
                    if let Some(s) = &mut suffix {
                        s.push(anchor);
                    }
                    if let Some(table) = &mut grams {
                        table.push(anchor);
                    }
                    done = !emit(anchor, lg) || st.completion_tokens == max;
                }
                let matched = proposals.get(i) == Some(&anchor);
                accepted += usize::from(matched && !stop(anchor));
                if done || !matched {
                    break;
                }
            }
            self.commit(&batch[..keep], true);
            if copied {
                suffix.as_mut().unwrap().record(n - 1, accepted);
            }
            if drafted && let Some(policy) = &mut budget {
                cap = policy.next(cap, accepted, now_s() - t, (accepted + 1).min(limit));
            }
            st.spec_steps += 1;
            st.draft_proposed += n - 1;
            st.draft_accepted += accepted;
            if done {
                self.last.copy_from_slice(&self.e.logits(keep)[(keep - 1) * VOCAB..]);
                break;
            }
        }
        if st.completion_tokens == max {
            st.finish = "length".into();
        }
        st.t_gen = now_s() - t0;
        eprintln!(
            "[request] prompt {} tok ({} cached), {:.1} tok/s | gen {} tok, {:.2} tok/s ({} / {} drafts accepted) | {}",
            ids.len(),
            cached,
            (ids.len() - cached) as f64 / st.t_prompt.max(1e-9),
            st.completion_tokens,
            (st.completion_tokens - 1) as f64 / st.t_gen.max(1e-9),
            st.draft_accepted,
            st.draft_proposed,
            st.finish
        );
        st
    }
}
