//! Mistral 5 Nano Preview (`nemochonk`). The CLI and HTTP server share prompt
//! checkpoints, the target sampler, and rollback of speculative GDP updates.
mod attention;
pub(crate) mod chat;
mod cli;
mod engine;
mod experts;
mod gdp;
pub(crate) mod graph;
pub(crate) mod image;
mod model;
pub(crate) mod ngram;
mod storage;
mod vision;

use crate::generate::DraftBudget;
use crate::model::GpuMat;
use crate::sampler::{Sampler, SamplerParams};
use crate::server::{GenStats, PromptCache};
use crate::suffix::SuffixProposer;
use crate::util::now_s;
pub use cli::run;
use engine::Engine;
use graph::Graph;
use image::Image;

pub(crate) fn effort_name(effort: f64) -> &'static str {
    if effort >= 0.99 {
        "max"
    } else if effort >= 0.9 {
        "high"
    } else {
        "low"
    }
}

pub(crate) struct Session {
    e: Engine,
    eos: i32,
    tokens: Vec<i32>,
    last: Vec<f32>,
    cache: PromptCache,
    // Identical image placeholder IDs can represent different pixels.
    image_start: Option<usize>,
}

impl Session {
    fn new(e: Engine, eos: i32) -> Self {
        let cache = PromptCache::new(e.opt.slots);
        Self { e, eos, tokens: vec![], last: vec![], cache, image_start: None }
    }

    pub fn context(&self) -> usize {
        self.e.opt.ctx
    }
    pub fn has_vision(&self) -> bool {
        self.e.opt.mmproj.is_some()
    }

    fn prefill(&mut self, ids: &[i32], images: &[Image]) -> usize {
        let start = if images.is_empty() { None } else { ids.iter().position(|&i| i == 10) };
        let common = self
            .tokens
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(self.image_start.unwrap_or(usize::MAX))
            .min(start.unwrap_or(usize::MAX));
        self.image_start = start;
        let saved = self.cache.branch(common);
        if common < self.tokens.len() {
            if let Some((slot, c)) = saved {
                self.e.snapshot(slot, true);
                self.tokens.truncate(c.len);
                self.last.clone_from(&c.logits);
            } else {
                self.tokens.clear();
            }
        }
        let cached = self.tokens.len();
        if cached == 0 {
            self.e.reset();
        }
        if cached == ids.len() {
            return cached;
        }
        let features = self.e.encode_images(images);
        let mut rows = features.as_slice();
        for chunk in ids[cached..].chunks(self.e.opt.batch) {
            let pos = self.tokens.len();
            self.e.forward(chunk, pos, false, pos + chunk.len() == ids.len(), &mut rows);
            self.tokens.extend_from_slice(chunk);
        }
        assert!(rows.is_empty());
        self.last.clear();
        self.last.extend_from_slice(self.e.logits(1));
        if let Some(slot) = self.cache.save(ids.len(), &self.last) {
            self.e.snapshot(slot, false);
        }
        cached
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
        let t0 = now_s();
        let mut sampler = Sampler::new(sp);
        let mut anchor = sampler.sample(&self.last);
        if anchor == self.eos {
            return st;
        }
        st.completion_tokens = 1;
        let more = emit(anchor, &self.last);
        let limit = self.e.opt.draft.min(self.e.opt.batch - 1);
        let mut suffix = (limit > 0 && self.e.opt.suffix).then(|| SuffixProposer::new(limit));
        if let Some(s) = &mut suffix {
            s.extend(ids);
            s.push(anchor);
        }
        let mut grams = (limit > 0 && self.e.opt.ngram).then(|| ngram::Ngrams::new(ids, max));
        if let Some(table) = &mut grams {
            table.push(anchor);
        }
        let neural = limit > 0 && self.e.has_mtp();
        if neural {
            self.e.set_prompt(ids);
            self.e.observe(&[anchor]);
        }
        let mut policy = (neural && self.e.opt.auto).then(|| DraftBudget::new(limit));
        let mut cap = limit;
        let mut draft = Vec::with_capacity(limit);
        let mut batch = [0; 8];
        self.e.profile();
        while more && st.completion_tokens < max {
            let pos = self.tokens.len();
            let room = (max - st.completion_tokens).min(limit);
            draft.clear();
            if let Some(s) = &suffix {
                if neural {
                    s.propose_copy(room, &mut draft);
                } else {
                    s.propose(room, &mut draft);
                }
            }
            let copy = !draft.is_empty();
            if !copy && let Some(table) = &grams {
                table.propose(room, &mut draft);
                // Don't displace the neural drafter with an isolated match.
                if neural && draft.len() == 1 && room > 1 {
                    draft.clear();
                }
            }
            let lookup = !draft.is_empty();
            let t = now_s();
            if !lookup && neural {
                self.e.propose(anchor, pos, cap.min(room), &mut draft);
            }
            let n = draft.len() + 1;
            batch[0] = anchor;
            batch[1..n].copy_from_slice(&draft);
            self.e.forward(&batch[..n], pos, n > 1, true, &mut &[][..]);
            // Exactly one target draw per output. A matching draft lets us use
            // the next row; a mismatch is already the next verified anchor.
            let mut keep = 0;
            let mut stop = false;
            let mut accepted = 0;
            for (row, lg) in self.e.logits(n).chunks_exact(self.e.vocab).enumerate() {
                keep = row + 1;
                anchor = sampler.sample(lg);
                stop = anchor == self.eos;
                if !stop {
                    st.completion_tokens += 1;
                    if let Some(s) = &mut suffix {
                        s.push(anchor);
                    }
                    if let Some(table) = &mut grams {
                        table.push(anchor);
                    }
                    stop = !emit(anchor, lg);
                }
                let matched = draft.get(row) == Some(&anchor);
                accepted += usize::from(matched && anchor != self.eos);
                if stop || st.completion_tokens == max || !matched {
                    break;
                }
            }
            if n > 1 {
                self.e.commit(pos, keep);
            }
            self.tokens.extend_from_slice(&batch[..keep]);
            if neural && !stop {
                self.e.observe(&batch[1..keep]);
                self.e.observe(&[anchor]);
            }
            if copy {
                suffix.as_mut().unwrap().record(draft.len(), accepted);
            } else if neural && !lookup {
                let next = (accepted + 1).min(limit);
                cap = if let Some(b) = &mut policy { b.next(cap, accepted, now_s() - t, next) } else { next };
            }
            st.spec_steps += 1;
            st.draft_proposed += draft.len();
            st.draft_accepted += accepted;
            if stop || st.completion_tokens == max {
                self.last.clear();
                self.last.extend_from_slice(&self.e.logits(keep)[(keep - 1) * self.e.vocab..]);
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
