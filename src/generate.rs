// Shared autoregressive + speculative decoding loop (DSpark, DFlash2 or CPU suffix drafts; used by CLI and server).
use crate::dflash::DFlash;
use crate::dspark::{Dspark, DsparkDraw};
use crate::engine::Engine;
use crate::model::Model;
use crate::sampler::Sampler;
use crate::suffix::SuffixProposer;
use crate::util::now_s;

/// Draft source for speculative decoding. The suffix proposer must already hold the prompt (`reset`).
pub enum Drafter<'a> {
    Dspark(&'a mut Dspark),
    Dflash(&'a mut DFlash),
    Suffix(&'a mut SuffixProposer),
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
    let mut r = DecodeResult {
        last_logits: initial_logits[..n_vocab].to_vec(),
        ..Default::default()
    };
    if max_tokens == 0 {
        r.hit_length = true;
        return r;
    }

    let Some(mut drafter) = drafter else {
        let mut lg = r.last_logits.clone();
        loop {
            let next = sm.sample(&lg);
            if next == eos || next == end_sampling {
                break;
            }
            r.generated += 1;
            if !on_token(next, &lg) {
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
            let new_lg = e.forward(m, &[next], false);
            lg.copy_from_slice(&new_lg[..n_vocab]);
            on_commit(p0, &[next], 1, 0);
        }
        r.last_logits = lg;
        return r;
    };

    let mut lg = r.last_logits.clone();
    let mut anchor = sm.sample(&lg);
    if anchor == eos || anchor == end_sampling {
        return r;
    }
    r.generated += 1;
    if !on_token(anchor, &lg) {
        return r;
    }
    if let Drafter::Suffix(sp) = &mut drafter {
        sp.push(anchor);
    }
    if r.generated >= max_tokens {
        r.hit_length = true;
        return r;
    }
    if e.pos >= e.n_ctx {
        r.hit_length = true;
        return r;
    }

    let mut dt: Vec<i32> = Vec::with_capacity(Dspark::MAX_DRAFT.max(Engine::NT));
    let mut vt: Vec<i32> = Vec::with_capacity(Dspark::MAX_DRAFT.max(Engine::NT) + 1);
    let mut draws: Vec<DsparkDraw> = Vec::with_capacity(Dspark::MAX_DRAFT);
    let mut uniforms = [0.0f32; Dspark::MAX_DRAFT];
    let mut pend_dflash_inj: Option<(u64, u32, i32, i32)> = None;
    loop {
        let room_ctx = e.n_ctx.saturating_sub(e.pos + 1);
        let room_gen = max_tokens.saturating_sub(r.generated);
        let limit = draft_n.min(room_ctx).min(room_gen.saturating_sub(1));
        let k = match &mut drafter {
            Drafter::Dspark(_) => limit,
            Drafter::Dflash(d) => d.draft_len(limit),
            Drafter::Suffix(sp) => {
                // all_logits verify takes <= NT tokens including the anchor
                sp.propose(limit.min(Engine::NT - 1), &mut dt);
                dt.len()
            }
        };
        let p0 = e.pos;
        let t_step = now_s();
        if k == 0 {
            if let Some((taps, stride, ip, n_commit)) = pend_dflash_inj.take()
                && let Drafter::Dflash(d) = &mut drafter
            {
                d.inject(e, taps, stride, ip, n_commit);
            }
            let new_lg = e.forward(m, &[anchor], false);
            lg.copy_from_slice(&new_lg[..n_vocab]);
            match &mut drafter {
                Drafter::Dspark(d) => {
                    let taps = e.taps_addr();
                    let stride = e.tap_stride();
                    d.inject(e, taps, stride, p0 as i32, 1);
                }
                Drafter::Dflash(d) => {
                    let taps = e.taps_addr();
                    let stride = e.tap_stride();
                    d.inject(e, taps, stride, p0 as i32, 1);
                    d.record_plain(now_s() - t_step);
                }
                Drafter::Suffix(_) => {}
            }
            on_commit(p0, &[anchor], 1, 0);
            anchor = sm.sample(&lg);
            if anchor == eos || anchor == end_sampling {
                break;
            }
            r.generated += 1;
            if !on_token(anchor, &lg) {
                break;
            }
            if let Drafter::Suffix(sp) = &mut drafter {
                sp.push(anchor);
            }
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
            Drafter::Dflash(d) => {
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
        let use_draws = stochastic && !matches!(drafter, Drafter::Suffix(_));
        vt.clear();
        vt.push(anchor);
        vt.extend_from_slice(&dt[..k]);

        let all_lg_vec = e.forward(m, &vt, true).to_vec();
        let (n_acc, bonus) = sm.verify_draft(
            &all_lg_vec,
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
            if !on_token(dt[s], &all_lg_vec[s * n_vocab..(s + 1) * n_vocab]) {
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
            Drafter::Dflash(d) => {
                let taps = e.taps_addr();
                let stride = e.tap_stride();
                pend_dflash_inj = Some((taps, stride, p0 as i32, n_commit as i32));
                d.record(k, n_acc, now_s() - t_step);
            }
            Drafter::Suffix(sp) => {
                sp.record(k, n_acc);
                // vt[0] (the anchor) is already in the history
                sp.extend(&vt[1..n_commit]);
            }
        }
        let last_off = (n_commit - 1) * n_vocab;
        lg.copy_from_slice(&all_lg_vec[last_off..last_off + n_vocab]);

        if stop_at.is_some() {
            break;
        }
        if bonus == eos || bonus == end_sampling {
            break;
        }
        r.generated += 1;
        if !on_token(bonus, &all_lg_vec[n_acc * n_vocab..(n_acc + 1) * n_vocab]) {
            break;
        }
        if let Drafter::Suffix(sp) = &mut drafter {
            sp.push(bonus);
        }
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
        && let Drafter::Dflash(d) = &mut drafter
    {
        d.inject(e, taps, stride, ip, n_commit);
    }

    r.last_logits = lg;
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
