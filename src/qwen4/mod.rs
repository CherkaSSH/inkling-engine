//! Qwen3.8-Flash-Next (`qwen4exp`) fork: loader and Vulkan forward pass.
pub mod dflash;
pub mod cli;
pub mod engine;
pub mod experts;
pub mod model;

use crate::generate::{DraftBudget, DraftOptions};
use crate::suffix::SuffixProposer;
use crate::util::now_s;
use dflash::Q4DFlash;
use engine::{MAX_VERIFY, Q4Engine};
use model::Q4Model;

#[derive(Clone, Copy)]
pub(crate) struct DraftConfig {
    pub k: usize,
    pub confidence: f32,
    pub suffix: bool,
    pub opts: DraftOptions,
}

impl DraftConfig {
    pub fn enabled(self, m: &Q4Model, e: &Q4Engine, dflash: bool) -> bool {
        self.k != 0 && e.max_t > 1 && (self.suffix || dflash || m.mtp.is_some())
    }
}

/// Per-request policy shared by chat, raw completions and the HTTP server.
/// Copy rounds have no neural projection cost and must not train this policy.
pub(crate) struct DraftPlan {
    cap: usize,
    max: usize,
    floor: usize,
    budget: Option<DraftBudget>,
    started: f64,
    confidence: f32,
    suffix: Option<SuffixProposer>,
    pub copied: bool,
}

impl DraftPlan {
    pub fn new(m: &Q4Model, e: &mut Q4Engine, df: Option<&mut Q4DFlash>, cfg: DraftConfig, prompt: &[i32]) -> Self {
        let max = cfg.k.min(MAX_VERIFY.min(e.max_t) - 1);
        let suffix = cfg.suffix.then(|| {
            let mut s = SuffixProposer::qwen(max, df.is_some() || m.mtp.is_some());
            s.extend(prompt);
            s
        });
        let opts = cfg.opts;
        let floor = if df.is_some() && !e.is_streaming() { 3.min(max) } else { 1 };
        if let Some(d) = df {
            d.set_draft_vocab(opts.vocab, prompt);
        } else {
            e.set_draft_vocab(opts.vocab, prompt);
        }
        Self {
            cap: max, max, floor, budget: opts.auto.then(|| DraftBudget::new(max)),
            started: 0.0, confidence: cfg.confidence, suffix, copied: false,
        }
    }

    /// `emitted` = accepted drafts followed by the new anchor. The preceding
    /// verified batch has the same length, but starts one position earlier.
    pub fn propose(
        &mut self, m: &Q4Model, e: &mut Q4Engine, df: Option<&mut Q4DFlash>,
        emitted: &[i32], pos: usize, verified: bool,
    ) -> Vec<i32> {
        let room = e.n_ctx - pos - 1;
        let mut drafts = Vec::new();
        if let Some(s) = &mut self.suffix {
            s.extend(emitted);
            s.propose(room, &mut drafts);
        }
        self.copied = !drafts.is_empty();
        let k = self.cap.min(room);
        if self.budget.is_some() && !self.copied {
            self.started = now_s();
        }
        if let Some(d) = df {
            d.observe_tokens(emitted);
            let n = if verified { emitted.len() } else { 0 };
            if self.copied {
                d.inject(e, pos - n, n);
            } else {
                let anchor = *emitted.last().unwrap();
                drafts = d.inject_and_draft(m, e, pos - n, n, anchor, pos, k);
            }
        } else if m.mtp.is_some() {
            e.observe_tokens(emitted);
            let start = pos + 1 - emitted.len();
            if self.copied {
                e.mtp_advance(m, emitted, start, verified);
            } else {
                drafts = e.draft(m, emitted, start, k, verified, self.confidence);
            }
        }
        drafts
    }

    pub fn record(&mut self, n: usize, accepted: usize) {
        if self.copied {
            self.suffix.as_mut().unwrap().record(n, accepted);
            return;
        }
        let fallback = if n == accepted { (n + 1).min(self.max) } else { (accepted + 1).max(self.floor) };
        self.cap = match &mut self.budget {
            Some(b) => b.next(self.cap, accepted, now_s() - self.started, fallback),
            None => fallback,
        };
    }
}

