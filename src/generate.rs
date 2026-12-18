// Shared autoregressive + speculative decoding loop (DSpark, DFlash2 or CPU suffix drafts; used by CLI and server).
use crate::dflash::DFlash;
use crate::dspark::{Dspark, DsparkDraw};
use crate::engine::Engine;
use crate::model::Model;
use crate::sampler::Sampler;
use crate::suffix::SuffixProposer;
use crate::util::now_s;

#[derive(Clone, Copy, Default, Debug)]
pub struct DraftOptions {
    pub vocab: usize,
    pub auto: bool,
}

/// Projection rows are independent. Retain the chunk straddling a checkpoint's
/// first visible key; a zero-sized window denotes unrestricted attention.
pub(crate) fn draft_chunk_visible(chunk_end: usize, checkpoint: usize, window: usize) -> bool {
    window == 0 || chunk_end > checkpoint.saturating_sub(window)
}

/// Estimate seconds per emitted token for each neural draft budget. A rejected
/// draft still earns the target's bonus token. Include drafting AND verification.
pub(crate) struct DraftBudget {
    max: usize,
    rounds: usize,
    costs: [f64; 16], // Glimmer DFlash-2 verifies blocks of one anchor and up to 15 drafts.
}

impl DraftBudget {
    pub(crate) fn new(max: usize) -> Self {
        Self { max, rounds: 0, costs: [0.0; 16] }
    }

    pub(crate) fn next(&mut self, requested: usize, accepted: usize, elapsed: f64, fallback: usize) -> usize {
        let cost = elapsed.max(1e-9) / (accepted + 1) as f64;
        let old = &mut self.costs[requested];
        *old = if *old == 0.0 { cost } else { 0.75 * *old + 0.25 * cost };
        self.rounds += 1;
        if self.rounds < 3 || self.rounds.is_multiple_of(8) {
            return fallback;
        }
        // Try each length once, then periodically re-probe as the workload changes.
        if self.rounds % 8 == 7 {
            return 1 + (self.rounds / 8) % self.max;
        }
        (1..=self.max).min_by(|&a, &b| self.costs[a].total_cmp(&self.costs[b])).unwrap()
    }
}

/// A hybrid drafter attempts prompt lookup before paying for neural proposals.
pub enum Drafter<'a> {
    Dspark(&'a mut Dspark),
    Dflash(&'a mut DFlash, Option<&'a mut SuffixProposer>),
    Suffix(&'a mut SuffixProposer),
}

impl<'a> Drafter<'a> {
    pub fn prepare(
        ds: Option<&'a mut Dspark>,
        df: Option<&'a mut DFlash>,
        mut suffix: Option<&'a mut SuffixProposer>,
        opts: DraftOptions,
        ids: &[i32],
        append: bool,
    ) -> Option<Self> {
        if let Some(d) = ds {
            return Some(Self::Dspark(d));
        }
        if let Some(sp) = &mut suffix {
            if append {
                sp.extend(ids);
            } else {
                sp.reset(ids);
            }
        }
        if let Some(d) = df {
            d.reset_adaptive();
            d.set_draft_auto(opts.auto);
            d.set_draft_vocab(opts.vocab, ids);
            Some(Self::Dflash(d, suffix))
        } else {
            suffix.map(Self::Suffix)
        }
    }

    fn observe(&mut self, ids: &[i32]) {
        match self {
            Self::Dflash(df, sp) => {
                df.observe_tokens(ids);
                if let Some(sp) = sp {
                    sp.extend(ids);
                }
            }
            Self::Suffix(sp) => sp.extend(ids),
            Self::Dspark(_) => {}
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DecodeResult {
    pub generated: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub spec_steps: usize,
    pub hit_length: bool,
    pub last_logits: Vec<f32>,
}

/// Generates up to `max_tokens` starting from prompt logits `initial_logits` (length `n_vocab`).
///   `on_token(tok, logits)` -> return `false` to stop early.
///   `on_commit(pos0, toks, n_commit, n_invalidated)` -> invoked whenever tokens are committed to KV.
#[allow(clippy::too_many_arguments)]
pub fn decode_tokens<F, C>(
    m: &mut Model,
    e: &mut Engine,
    drafter: Option<Drafter>,
    draft_n: usize,
    sm: &mut Sampler,
    n_vocab: usize,
    eos: i32,
    end_sampling: i32,
    max_tokens: usize,
    initial_logits: &[f32],
    mut on_token: F,
    mut on_commit: C,
) -> DecodeResult
where
    F: FnMut(i32, &[f32]) -> bool,
    C: FnMut(usize, &[i32], usize, usize),
{
    let mut r = DecodeResult::default();
    let initial_logits = &initial_logits[..n_vocab];
    if max_tokens == 0 {
        r.last_logits = initial_logits.to_vec();
        r.hit_length = true;
        return r;
    }

    let Some(mut drafter) = drafter else {
        let mut lg = initial_logits;
        loop {
            let next = sm.sample(lg);
            if next == eos || next == end_sampling {
                break;
            }
            r.generated += 1;
            if !on_token(next, lg) {
                break;
            }
            if r.generated >= max_tokens {
                r.hit_length = true;
                break;
            }
            if e.pos >= e.n_ctx {
                r.hit_length = true;
                break;
            }
            let p0 = e.pos;
            e.forward(m, &[next], false);
            lg = e.out_logits_slice(n_vocab);
            on_commit(p0, &[next], 1, 0);
        }
        r.last_logits = lg.to_vec();
        return r;
    };

    let mut anchor = sm.sample(initial_logits);
    if anchor == eos || anchor == end_sampling {
        r.last_logits = initial_logits.to_vec();
        return r;
    }
    r.generated += 1;
    if !on_token(anchor, initial_logits) {
        r.last_logits = initial_logits.to_vec();
        return r;
    }
    drafter.observe(&[anchor]);
    if r.generated >= max_tokens || e.pos >= e.n_ctx {
        r.hit_length = true;
        r.last_logits = initial_logits.to_vec();
        return r;
    }

    let mut dt: Vec<i32> = Vec::with_capacity(Dspark::MAX_DRAFT.max(Engine::NT));
    let mut vt: Vec<i32> = Vec::with_capacity(Dspark::MAX_DRAFT.max(Engine::NT) + 1);
    let mut draws: Vec<DsparkDraw> = Vec::with_capacity(Dspark::MAX_DRAFT);
    let mut uniforms = [0.0f32; Dspark::MAX_DRAFT];
    let mut pend_dflash_inj: Option<(u64, u32, i32, i32)> = None;
    let mut last_off;
    loop {
        let room_ctx = e.n_ctx.saturating_sub(e.pos + 1);
        let room_gen = max_tokens.saturating_sub(r.generated);
        let limit = draft_n.min(room_ctx).min(room_gen.saturating_sub(1));
        dt.clear();
        let k = match &mut drafter {
            Drafter::Dspark(_) => limit,
            Drafter::Dflash(d, sp) => {
                if let Some(sp) = sp {
                    sp.propose_copy(limit, &mut dt);
                }
                if dt.is_empty() { d.draft_len(limit) } else { dt.len() }
            }
            Drafter::Suffix(sp) => {
                // all_logits verify takes <= NT tokens including the anchor
                sp.propose(limit.min(Engine::NT - 1), &mut dt);
                dt.len()
            }
        };
        let copy = !dt.is_empty();
        let p0 = e.pos;
        let t_step = now_s();
        // Copy proposals skip the network, but the next target call overwrites the taps.
        if (k == 0 || copy)
            && let Some((taps, stride, ip, n_commit)) = pend_dflash_inj.take()
            && let Drafter::Dflash(d, _) = &mut drafter
        {
            d.inject(e, taps, stride, ip, n_commit);
        }
        if k == 0 {
            e.forward(m, &[anchor], false);
            last_off = 0;
            match &mut drafter {
                Drafter::Dspark(d) => {
                    let taps = e.taps_addr();
                    let stride = e.tap_stride();
                    d.inject(e, taps, stride, p0 as i32, 1);
                }
                Drafter::Dflash(d, _) => {
                    let taps = e.taps_addr();
                    let stride = e.tap_stride();
                    d.inject(e, taps, stride, p0 as i32, 1);
                    d.record_plain(now_s() - t_step);
                }
                Drafter::Suffix(_) => {}
            }
            on_commit(p0, &[anchor], 1, 0);
            let lg = e.out_logits_slice(n_vocab);
            anchor = sm.sample(lg);
            if anchor == eos || anchor == end_sampling {
                break;
            }
            r.generated += 1;
            if !on_token(anchor, lg) {
                break;
            }
            drafter.observe(&[anchor]);
            if r.generated >= max_tokens {
                r.hit_length = true;
                break;
            }
            if e.pos >= e.n_ctx {
                r.hit_length = true;
                break;
            }
            continue;
        }

        let stochastic = sm.temp() > 0.0;
        match &mut drafter {
            Drafter::Dspark(d) => {
                if stochastic {
                    for u in uniforms.iter_mut().take(k) {
                        *u = sm.next_uniform();
                    }
                }
                d.draft(
                    m,
                    e,
                    anchor,
                    p0 as i32,
                    k as i32,
                    sm.temp(),
                    if stochastic { Some(&uniforms[..k]) } else { None },
                    &mut dt,
                    if stochastic { Some(&mut draws) } else { None },
                );
            }
            Drafter::Dflash(_, _) if copy => {}
            Drafter::Dflash(d, _) => {
                if stochastic {
                    for u in uniforms.iter_mut().take(k) {
                        *u = sm.next_uniform();
                    }
                }
                d.inject_and_draft(
                    m,
                    e,
                    pend_dflash_inj.take(),
                    anchor,
                    p0 as i32,
                    k as i32,
                    sm.temp(),
                    if stochastic { Some(&uniforms[..k]) } else { None },
                    &mut dt,
                    if stochastic { Some(&mut draws) } else { None },
                );
            }
            Drafter::Suffix(_) => {}
        }
        // suffix drafts are deterministic proposals (no draw distribution)
        let use_draws = stochastic && !copy;
        vt.clear();
        vt.push(anchor);
        vt.extend_from_slice(&dt[..k]);

        let all_lg = e.forward(m, &vt, true);
        let (n_acc, bonus) = sm.verify_draft(
            all_lg,
            n_vocab,
            &dt[..k],
            if use_draws { Some(&draws[..k]) } else { None },
        );
        r.draft_proposed += k;
        r.draft_accepted += n_acc;
        r.spec_steps += 1;

        let mut stop_at: Option<usize> = None;
        for s in 0..n_acc {
            if dt[s] == eos || dt[s] == end_sampling {
                stop_at = Some(s);
                break;
            }
            r.generated += 1;
            if !on_token(dt[s], &all_lg[s * n_vocab..(s + 1) * n_vocab]) {
                stop_at = Some(s);
                break;
            }
            if r.generated >= max_tokens {
                r.hit_length = true;
                stop_at = Some(s);
                break;
            }
        }

        let n_commit = stop_at.map(|s| s + 1).unwrap_or(n_acc + 1);
        e.pos = p0 + n_commit;
        on_commit(p0, &vt[..n_commit], n_commit, k + 1 - n_commit);
        match &mut drafter {
            Drafter::Dspark(d) => {
                let taps = e.taps_addr();
                let stride = e.tap_stride();
                d.inject(e, taps, stride, p0 as i32, n_commit as i32);
            }
            Drafter::Dflash(d, sp) => {
                let taps = e.taps_addr();
                let stride = e.tap_stride();
                pend_dflash_inj = Some((taps, stride, p0 as i32, n_commit as i32));
                if copy {
                    if let Some(sp) = sp {
                        sp.record(k, n_acc);
                    }
                } else {
                    d.record(k, n_acc, now_s() - t_step);
                }
            }
            Drafter::Suffix(sp) => sp.record(k, n_acc),
        }
        // The anchor is already in the history. Never learn rejected tokens.
        drafter.observe(&vt[1..n_commit]);
        // Drafter injection uses separate buffers. The target rows stay
        // mapped until the next forward, including across a partial commit.
        last_off = (n_commit - 1) * n_vocab;

        if stop_at.is_some() {
            break;
        }
        if bonus == eos || bonus == end_sampling {
            break;
        }
        r.generated += 1;
        if !on_token(bonus, &e.out_logits_slice(last_off + n_vocab)[last_off..]) {
            break;
        }
        drafter.observe(&[bonus]);
        if r.generated >= max_tokens {
            r.hit_length = true;
            break;
        }
        if e.pos >= e.n_ctx {
            r.hit_length = true;
            break;
        }
        anchor = bonus;
    }
    if let Some((taps, stride, ip, n_commit)) = pend_dflash_inj.take()
        && let Drafter::Dflash(d, _) = &mut drafter
    {
        d.inject(e, taps, stride, ip, n_commit);
    }

    r.last_logits = e.out_logits_slice(last_off + n_vocab)[last_off..].to_vec();
    r
}

/// Warm up Vulkan pipelines for batched prefill (>16), small batch (2..8), single-token decode (1), DSpark/DFlash2
/// and the all-logits verify of speculative drafts (`spec_verify`: suffix drafts), then reset engine/drafter state
/// and counters so the first real request starts cleanly.
pub fn warmup_engine(
    m: &mut Model,
    e: &mut Engine,
    mut d: Option<&mut Dspark>,
    mut df: Option<&mut DFlash>,
    draft_n: usize,
    spec_verify: bool,
) {
    if m.experts_unloaded() {
        m.reload_experts(true);
    }
    let n_xmx = e.ubatch.min(e.n_ctx).clamp(1, crate::engine::MOE_MM_MAX + 1);
    let warm = vec![0i32; n_xmx];

    // 1. Batched prefill path (ntok > 16 -> XMX dense/ctrl/attn/MoE; or 9..16 if ubatch <= 16)
    e.reset();
    if let Some(d_ref) = d.as_deref_mut() {
        d_ref.reset();
    }
    if let Some(df_ref) = df.as_deref_mut() {
        df_ref.reset();
    }
    e.forward(m, &warm, false);
    if let Some(d_ref) = d.as_deref_mut() {
        let taps = e.taps_addr();
        let stride = e.tap_stride();
        d_ref.inject(e, taps, stride, 0, warm.len() as i32);
    } else if let Some(df_ref) = df.as_deref_mut() {
        let taps = e.taps_addr();
        let stride = e.tap_stride();
        df_ref.inject(e, taps, stride, 0, warm.len() as i32);
    }

    // 2. Drafter paths (temp > 0 exercises stochastic sampling; draft_n == 1 exercises n=1 LM head if draft_n > 1)
    if let Some(d_ref) = d.as_deref_mut() {
        let mut dt = Vec::new();
        let pos = e.pos as i32;
        d_ref.draft(m, e, warm[0], pos, draft_n as i32, 1.0, None, &mut dt, None);
        if draft_n > 1 {
            d_ref.draft(m, e, warm[0], pos, 1, 0.0, None, &mut dt, None);
        }
    } else if let Some(df_ref) = df.as_deref_mut() {
        let mut dt = Vec::new();
        let pos = e.pos as i32;
        let nd = draft_n.min(DFlash::MAX_DRAFT);
        df_ref.draft(m, e, warm[0], pos, nd as i32, 1.0, None, &mut dt, None);
        if nd > 1 {
            df_ref.draft(m, e, warm[0], pos, 1, 0.0, None, &mut dt, None);
        }
    }

    // 3. Small-batch path (2..8 -> DP4A matvec/MoE, plus the all_logits LM head of speculative verify)
    let spec = d.is_some() || df.is_some() || spec_verify;
    let n_med = e.n_ctx.min(if spec { (draft_n + 1).max(2) } else { 2 });
    if (2..=Engine::NT).contains(&n_med) {
        e.reset();
        e.forward(m, &warm[..n_med], spec);
        if let Some(d_ref) = d.as_deref_mut() {
            let taps = e.taps_addr();
            let stride = e.tap_stride();
            d_ref.inject(e, taps, stride, 0, n_med as i32);
        } else if let Some(df_ref) = df.as_deref_mut() {
            let taps = e.taps_addr();
            let stride = e.tap_stride();
            df_ref.inject(e, taps, stride, 0, n_med as i32);
        }
    }

    // 4. Single-token decode path (ntok == 1)
    e.reset();
    e.forward(m, &warm[..1], false);
    if let Some(d_ref) = d.as_deref_mut() {
        let taps = e.taps_addr();
        let stride = e.tap_stride();
        d_ref.inject(e, taps, stride, 0, 1);
    } else if let Some(df_ref) = df.as_deref_mut() {
        let taps = e.taps_addr();
        let stride = e.tap_stride();
        df_ref.inject(e, taps, stride, 0, 1);
    }

    e.reset();
    e.timing = Default::default();
    if let Some(d_ref) = d {
        d_ref.reset();
        d_ref.timing = Default::default();
    }
    if let Some(df_ref) = df {
        df_ref.reset();
    }
    m.moe_stats = Default::default();
}

#[cfg(test)]
mod tests {
    use super::{DraftBudget, draft_chunk_visible};

    #[test]
    fn shorter_round_can_beat_higher_acceptance() {
        let mut budget = DraftBudget::new(3);
        budget.next(3, 3, 0.12, 3);
        budget.next(1, 0, 0.04, 1);
        assert_eq!(budget.next(2, 1, 0.04, 2), 2);
        assert_eq!(budget.next(3, 3, 0.016, 3), 2);
        assert_eq!(budget.next(3, 3, 0.016, 3), 3);
    }

    #[test]
    fn retain_boundary_chunk_for_each_checkpoint() {
        let retained = |end, win| (1..=32).filter(|i| draft_chunk_visible(i * 1024, end, win)).collect::<Vec<_>>();
        assert_eq!(retained(32768, 2048), [31, 32]);
        assert_eq!(retained(32767, 2048), [30, 31, 32]);
        assert!(draft_chunk_visible(1024, 1024, 2048));
        assert!(draft_chunk_visible(1024, 32768, 0));
        assert!(draft_chunk_visible(15360, 16384, 2048));
    }
}
