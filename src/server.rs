// OpenAI-compatible HTTP server (/v1/chat/completions, /v1/completions, /v1/models) with prompt caching.
use std::io::Write;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{Map, Value, json};
use tiny_http::{Header, Method, Request, Response, StatusCode};

use crate::chat::{OutputDelta, OutputParser, parse_effort, render_chat, take_utf8};
use crate::die;
use crate::dflash::DFlash;
use crate::dspark::Dspark;
use crate::engine::Engine;
use crate::generate::{Drafter, decode_tokens, warmup_engine};
use crate::model::Model;
use crate::qwen4::dflash::Q4DFlash;
use crate::qwen4::engine::{MAX_VERIFY, Q4Engine};
use crate::qwen4::model::{Arch, Q4Model};
use crate::sampler::{Sampler, SamplerParams};
use crate::suffix::SuffixProposer;
use crate::tokenizer::Tokenizer;
use crate::util::{Mt19937_64, now_s, unix_now_s};

#[derive(Clone, Debug, Default)]
pub struct Q4ServerConfig {
    pub draft_k: usize,
    pub draft_conf: f32,
    pub use_suffix: bool,
}
#[derive(Clone, Debug)]
pub struct ServerOptions {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    /// default thinking effort when a request has no reasoning_effort
    pub effort: f64,
    /// defaults for unset sampling fields
    pub sp: SamplerParams,
    /// default completion budget (0: rest of the context)
    pub max_tokens: usize,
    /// prompt-cache checkpoints (each holds conv rings + sliding-window KV)
    pub cache_slots: usize,
    /// draft tokens per step (DSpark / DFlash2 1..7; suffix drafts cap at Engine::NT - 1)
    pub draft_n: usize,
    /// CPU suffix drafts (prompt + generated n-gram matches) when no neural drafter is loaded
    pub suffix: bool,
    /// seconds idle before unloading MoE experts (-1: 300s when streaming, 0: off)
    pub idle_unload_s: i32,
    /// warm up Vulkan pipelines before serving requests
    pub warmup: bool,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_id: String::new(),
            effort: 0.9,
            sp: SamplerParams::default(),
            max_tokens: 0,
            cache_slots: 1,
            draft_n: 3,
            suffix: false,
            idle_unload_s: -1,
            warmup: true,
        }
    }
}

// ---- helpers -------------------------------------------------------------------------------------

fn dump(j: &Value) -> String {
    serde_json::to_string(j).unwrap_or_else(|_| "null".to_string())
}

static ID_RNG: LazyLock<Mutex<Mt19937_64>> = LazyLock::new(|| Mutex::new(Mt19937_64::from_seed_or_entropy(0)));

fn random_id(prefix: &str) -> String {
    let v = ID_RNG.lock().unwrap_or_else(|p| p.into_inner()).next_u64();
    format!("{prefix}{v:016x}")
}

fn random_seed() -> u64 {
    // std::random_device yields 32 bits
    Mt19937_64::from_seed_or_entropy(0).next_u64() & 0xFFFF_FFFF
}

fn bytes_json(s: &[u8]) -> Value {
    Value::Array(s.iter().map(|&c| Value::from(c as i64)).collect())
}

fn compute_logprob(logits: &[f32], n_vocab: usize, tok_id: i32, top_k: usize, top: &mut Vec<(f32, i32)>) -> f32 {
    let lg = &logits[..n_vocab];
    let mx = lg.iter().copied().fold(lg[0], f32::max);
    let sum: f64 = lg.iter().map(|&v| (v as f64 - mx as f64).exp()).sum();
    let lse = mx as f64 + sum.ln();
    top.clear();
    if top_k > 0 {
        top.reserve(top_k + 1);
        let mut min_v = -1e30f32;
        let mut min_idx = 0usize;
        let rescan = |top: &[(f32, i32)]| {
            let mut mi = 0;
            for j in 1..top_k {
                if top[j].0 < top[mi].0 {
                    mi = j;
                }
            }
            mi
        };
        for (i, &v) in lg.iter().enumerate() {
            if top.len() < top_k {
                top.push((v, i as i32));
                if top.len() == top_k {
                    min_idx = rescan(top);
                    min_v = top[min_idx].0;
                }
            } else if v > min_v {
                top[min_idx] = (v, i as i32);
                min_idx = rescan(top);
                min_v = top[min_idx].0;
            }
        }
        top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for p in top.iter_mut() {
            p.0 = (p.0 as f64 - lse) as f32;
        }
    }
    (lg[tok_id as usize] as f64 - lse) as f32
}

fn chat_logprob_entry(tok: &Tokenizer, logits: &[f32], n_vocab: usize, id: i32, top_k: usize) -> Value {
    let mut top = Vec::new();
    let lp = compute_logprob(logits, n_vocab, id, top_k, &mut top);
    let top_arr: Vec<Value> = top
        .iter()
        .map(|&(tlp, tid)| {
            json!({"token": tok.decode(tid), "logprob": tlp, "bytes": bytes_json(&tok.decode_bytes(tid))})
        })
        .collect();
    json!({"token": tok.decode(id), "logprob": lp, "bytes": bytes_json(&tok.decode_bytes(id)), "top_logprobs": top_arr})
}

#[derive(Clone)]
struct GenParams {
    max_tokens: usize,
    sp: SamplerParams,
    stop: Vec<String>,
}

struct GenStats {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    draft_proposed: usize,
    draft_accepted: usize,
    spec_steps: usize,
    finish: String,
    t_prompt: f64,
    t_gen: f64,
}

impl Default for GenStats {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            draft_proposed: 0,
            draft_accepted: 0,
            spec_steps: 0,
            finish: "stop".to_string(),
            t_prompt: 0.0,
            t_gen: 0.0,
        }
    }
}

#[derive(Default)]
struct Checkpoint {
    toks: Vec<i32>,    // empty: unused slot
    logits: Vec<f32>, // after the last token
    used: u64,
}

// The engine plus the prompt cache; one request at a time (behind a Mutex).
//
// toks are the tokens whose state is in the engine (positions [0, E.pos)); cell_toks[p] is the token whose K/V
// was last written to full-attention cell p (cells past E.pos keep older sequences). A request reuses state:
//  - extend: toks is a prefix of the request, only the new tokens are evaluated;
//  - small rollback into the decoded tail: decode steps write every position's conv history, and the ring and the
//    sliding-window cells still hold positions >= pos - 13, so pos can simply move back;
//  - checkpoint: the deepest saved state (taken at the end of earlier prompts) that is a prefix of the request and
//    whose full-attention cells are still intact, i.e. the usual follow-up chat turn where the client re-sends the
//    conversation without the reasoning, or an edited / regenerated last message;
//  - otherwise start over.
struct InklingSession {
    m: Model,
    e: Engine,
    d: Option<Dspark>,
    df: Option<DFlash>,
    suffix: Option<SuffixProposer>,
    draft_n: usize,
    tok: Arc<Tokenizer>,
    end_sampling: i32,
    last_activity: f64,
    toks: Vec<i32>,
    cell_toks: Vec<i32>,
    last_logits: Vec<f32>,
    dec_start: i64, // positions >= dec_start were run with full conv history kept
    ckpts: Vec<Checkpoint>, // slot i <-> engine (+ drafter) state slot i
    clock: u64,
}

fn lcp(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn set_cell(cell_toks: &mut Vec<i32>, p: usize, t: i32) {
    if cell_toks.len() <= p {
        cell_toks.resize(p + 1, -1);
    }
    cell_toks[p] = t;
}

impl InklingSession {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: Model,
        e: Engine,
        d: Option<Dspark>,
        df: Option<DFlash>,
        suffix: Option<SuffixProposer>,
        draft_n: usize,
        tok: Arc<Tokenizer>,
        n_slots: usize,
    ) -> Self {
        let end_sampling = tok.find("<|content_model_end_sampling|>");
        Self {
            m,
            e,
            d,
            df,
            suffix,
            draft_n,
            tok,
            end_sampling,
            last_activity: now_s(),
            toks: Vec::new(),
            cell_toks: Vec::new(),
            last_logits: Vec::new(),
            dec_start: -1,
            ckpts: (0..n_slots).map(|_| Checkpoint::default()).collect(),
            clock: 0,
        }
    }

    fn n_vocab(&self) -> usize {
        self.m.hp.n_vocab
    }

    fn check_idle(&mut self, timeout_s: i32) {
        if !self.m.experts_unloaded() && (now_s() - self.last_activity) >= timeout_s as f64 {
            self.m.unload_experts(true);
        }
    }

    fn warmup(&mut self) {
        warmup_engine(&mut self.m, &mut self.e, self.d.as_mut(), self.df.as_mut(), self.draft_n, self.suffix.is_some());
        self.last_activity = now_s();
    }

    // Runs the prompt and samples until a stop token, max_tokens, or on_token returning false. on_token gets each
    // generated token (not the end-of-sampling token) along with the target logits for that token.
    fn generate<F: FnMut(i32, &[f32]) -> bool>(&mut self, ids: &[i32], g: &GenParams, on_token: F) -> GenStats {
        if self.m.experts_unloaded() {
            self.m.reload_experts(true);
        }
        self.last_activity = now_s();
        let mut st = GenStats { prompt_tokens: ids.len(), ..Default::default() };
        let t0 = now_s();
        let lg = self.eval_prompt(ids, &mut st.cached_tokens);
        let t1 = now_s();
        let mut sm = Sampler::new(g.sp);
        let n_vocab = self.n_vocab();
        let eos = self.tok.eos;
        let toks = &mut self.toks;
        let cell_toks = &mut self.cell_toks;
        let drafter = match (self.d.as_mut(), self.df.as_mut(), self.suffix.as_mut()) {
            (Some(d), _, _) => Some(Drafter::Dspark(d)),
            (None, Some(df), _) => {
                df.reset_adaptive();
                Some(Drafter::Dflash(df))
            }
            (None, None, Some(sp)) => {
                sp.reset(ids);
                Some(Drafter::Suffix(sp))
            }
            (None, None, None) => None,
        };
        let r = decode_tokens(
            &mut self.m,
            &mut self.e,
            drafter,
            self.draft_n,
            &mut sm,
            n_vocab,
            eos,
            self.end_sampling,
            g.max_tokens,
            &lg,
            on_token,
            |p0: usize, committed: &[i32], n_commit: usize, n_invalidated: usize| {
                for (j, &c) in committed[..n_commit].iter().enumerate() {
                    set_cell(cell_toks, p0 + j, c);
                    toks.push(c);
                }
                for j in 0..n_invalidated {
                    set_cell(cell_toks, p0 + n_commit + j, -1);
                }
            },
        );
        self.last_logits.clear();
        self.last_logits.extend_from_slice(&r.last_logits[..n_vocab]);
        if r.hit_length {
            st.finish = "length".to_string();
        }
        st.completion_tokens = r.generated;
        st.draft_proposed = r.draft_proposed;
        st.draft_accepted = r.draft_accepted;
        st.spec_steps = r.spec_steps;
        st.t_prompt = t1 - t0;
        st.t_gen = now_s() - t1;
        self.last_activity = now_s();
        let pps = (st.prompt_tokens - st.cached_tokens) as f64 / st.t_prompt.max(1e-9);
        let gps = st.completion_tokens as f64 / st.t_gen.max(1e-9);
        if st.spec_steps > 0 {
            eprintln!(
                "[request] prompt {} tok ({} cached), {:.1} tok/s | gen {} tok, {:.2} tok/s (spec {:.2} tok/step, {:.1}% acc) | {}",
                st.prompt_tokens,
                st.cached_tokens,
                pps,
                st.completion_tokens,
                gps,
                (st.draft_accepted + st.spec_steps) as f64 / st.spec_steps as f64,
                100.0 * st.draft_accepted as f64 / st.draft_proposed.max(1) as f64,
                st.finish
            );
        } else {
            eprintln!(
                "[request] prompt {} tok ({} cached), {:.1} tok/s | gen {} tok, {:.2} tok/s | {}",
                st.prompt_tokens, st.cached_tokens, pps, st.completion_tokens, gps, st.finish
            );
        }
        st
    }

    fn eval_prompt(&mut self, req: &[i32], cached: &mut usize) -> Vec<f32> {
        let l = lcp(&self.toks, req);
        if l == req.len() && l == self.toks.len() && !self.last_logits.is_empty() {
            *cached = l;
            return self.last_logits.clone();
        }
        let want = l.min(req.len() - 1); // the last prompt token is always evaluated for its logits
        let mut start = 0usize;
        let ring = Engine::RING as i64;
        let max_rb = if self.d.is_some() { (ring - 3).min(Dspark::FRNN_RING as i64 - 1) } else { ring - 3 };
        if l == self.toks.len() && want == l {
            start = l;
        } else if self.dec_start >= 0 && want as i64 >= self.dec_start && self.e.pos as i64 - want as i64 <= max_rb {
            start = want;
        } else {
            // deepest checkpoint that is a prefix of the request with its full-attention cells intact
            let limit = lcp(&self.cell_toks, req);
            let mut best: Option<usize> = None;
            for (i, c) in self.ckpts.iter().enumerate() {
                if c.toks.is_empty() || c.toks.len() > limit {
                    continue; // also guarantees c.toks == req[0, size)
                }
                if best.is_none_or(|b| c.toks.len() > self.ckpts[b].toks.len()) {
                    best = Some(i);
                }
            }
            if let Some(best) = best {
                self.clock += 1;
                let c = &mut self.ckpts[best];
                c.used = self.clock;
                self.e.load_state(best);
                if let Some(d) = self.d.as_mut() {
                    d.load_state(best);
                } else if let Some(df) = self.df.as_mut() {
                    df.load_state(best);
                }
                self.e.pos = c.toks.len();
                self.toks = c.toks.clone();
                self.dec_start = -1;
                if c.toks.len() == req.len() {
                    *cached = req.len();
                    self.last_logits = c.logits.clone();
                    return self.last_logits.clone();
                }
                start = c.toks.len();
            }
        }
        self.e.pos = start;
        self.toks.truncate(start);
        *cached = start;
        for (p, &t) in req.iter().enumerate().skip(start) {
            set_cell(&mut self.cell_toks, p, t);
        }
        let n_vocab = self.n_vocab();
        let lg: Vec<f32> = {
            let d = &mut self.d;
            let df = &mut self.df;
            self.e
                .prefill(&mut self.m, &req[start..], |e: &mut Engine, p0: usize, cn: usize| {
                    if let Some(d) = d.as_mut() {
                        let (taps, stride) = (e.taps_addr(), e.tap_stride());
                        d.inject(e, taps, stride, p0 as i32, cn as i32);
                    } else if let Some(df) = df.as_mut() {
                        let (taps, stride) = (e.taps_addr(), e.tap_stride());
                        df.inject(e, taps, stride, p0 as i32, cn as i32);
                    }
                })[..n_vocab]
                .to_vec()
        };
        self.toks = req.to_vec();
        self.dec_start = req.len() as i64;
        if !self.ckpts.is_empty() {
            // checkpoint the end of this prompt (in a free or the least recently used slot)
            let mut slot = 0usize;
            for i in 0..self.ckpts.len() {
                if self.ckpts[i].toks == req {
                    slot = i;
                    break;
                }
                if self.ckpts[i].toks.is_empty()
                    || (!self.ckpts[slot].toks.is_empty() && self.ckpts[i].used < self.ckpts[slot].used)
                {
                    slot = i;
                }
            }
            self.e.save_state(slot);
            if let Some(d) = self.d.as_mut() {
                d.save_state(slot);
            } else if let Some(df) = self.df.as_mut() {
                df.save_state(slot);
            }
            self.clock += 1;
            self.ckpts[slot] = Checkpoint { toks: req.to_vec(), logits: lg.clone(), used: self.clock };
        }
        lg
    }
}

fn q4_argmax(v: &[f32]) -> i32 {
    v.iter().enumerate().fold(0usize, |b, (i, &x)| if x > v[b] { i } else { b }) as i32
}

fn q4_suffix_draft(hist: &[i32], max_k: usize, min_pat: usize) -> Option<Vec<i32>> {
    let n = hist.len();
    if n <= min_pat || max_k == 0 {
        return None;
    }
    for pat_len in (min_pat..=5.min(n - 1)).rev() {
        let pat = &hist[n - pat_len..n];
        let max_start = n - pat_len - 1;
        for s in (0..=max_start).rev() {
            if &hist[s..s + pat_len] == pat {
                let start = s + pat_len;
                let end = (start + max_k).min(n);
                if end > start {
                    return Some(hist[start..end].to_vec());
                }
            }
        }
    }
    None
}

struct Q4Session {
    m: Q4Model,
    e: Q4Engine,
    df: Option<Q4DFlash>,
    im_end: i32,
    eos: i32,
    draft_k: usize,
    draft_conf: f32,
    use_suffix: bool,
    toks: Vec<i32>,
    last_logits: Vec<f32>,
}

impl Q4Session {
    fn new(m: Q4Model, e: Q4Engine, df: Option<Q4DFlash>, tok: &Tokenizer, cfg: Q4ServerConfig) -> Self {
        let im_end = tok.find("<|im_end|>");
        let eos = m.files[0].get_int_or("tokenizer.ggml.eos_token_id", im_end as i64) as i32;
        Self {
            m,
            e,
            df,
            im_end,
            eos,
            draft_k: cfg.draft_k,
            draft_conf: cfg.draft_conf,
            use_suffix: cfg.use_suffix,
            toks: Vec::new(),
            last_logits: Vec::new(),
        }
    }

    fn forward_chunks(&mut self, ids: &[i32], pos0: usize) -> Vec<f32> {
        let Some(df) = self.df.as_mut() else {
            return self.e.forward(&self.m, ids, pos0);
        };
        let mut logits = Vec::new();
        let mut p = pos0;
        for chunk in ids.chunks(self.e.max_t) {
            logits = self.e.forward(&self.m, chunk, p);
            df.inject(&mut self.e, p, chunk.len());
            p += chunk.len();
        }
        logits
    }

    fn eval_prompt(&mut self, req: &[i32], cached: &mut usize) -> Vec<f32> {
        let l = lcp(&self.toks, req);
        if l == req.len() && l == self.toks.len() && !self.last_logits.is_empty() {
            *cached = l;
            return self.last_logits.clone();
        }
        let start = if l == self.toks.len() && l > 0 { l } else { 0 };
        *cached = start;
        let lg = self.forward_chunks(&req[start..], start);
        self.toks = req.to_vec();
        self.last_logits = lg.clone();
        lg
    }

    fn generate<F: FnMut(i32, &[f32]) -> bool>(&mut self, ids: &[i32], g: &GenParams, mut on_token: F) -> GenStats {
        let mut st = GenStats { prompt_tokens: ids.len(), ..Default::default() };
        let t0 = now_s();
        let mut lg = self.eval_prompt(ids, &mut st.cached_tokens);
        let t1 = now_s();
        let nv = self.m.hp.n_vocab;
        let (im_end, eos) = (self.im_end, self.eos);
        let is_stop = |t: i32| t == im_end || t == eos;
        let k = self.draft_k.min(MAX_VERIFY - 1);
        let use_spec = g.sp.temp <= 0.0 && k > 0 && (self.df.is_some() || self.m.mtp.is_some() || self.use_suffix);
        let max_new = g.max_tokens.min(self.e.n_ctx.saturating_sub(ids.len()));
        let mut pos = ids.len();

        if !use_spec || max_new == 0 {
            let mut sm = Sampler::new(g.sp);
            while st.completion_tokens < max_new {
                let next = sm.sample(&lg[..nv]);
                if is_stop(next) {
                    break;
                }
                st.completion_tokens += 1;
                let keep_going = on_token(next, &lg[..nv]);
                lg = self.forward_chunks(&[next], pos);
                self.toks.push(next);
                pos += 1;
                if !keep_going {
                    break;
                }
                if st.completion_tokens == max_new {
                    st.finish = "length".to_string();
                    break;
                }
            }
            self.last_logits = lg;
        } else {
            let mut x = q4_argmax(&lg[..nv]);
            if !is_stop(x) {
                st.completion_tokens = 1;
                let mut keep_going = on_token(x, &lg[..nv]);
                if !keep_going || st.completion_tokens == max_new {
                    if st.completion_tokens == max_new && keep_going {
                        st.finish = "length".to_string();
                    }
                    let tail = self.forward_chunks(&[x], pos);
                    self.toks.push(x);
                    self.last_logits = tail;
                } else {
                    let mut hist = self.toks.clone();
                    hist.push(x);
                    let mut kc = k;
                    let mut mtp_toks = vec![x];
                    let mut mtp_pos = pos;
                    let mut from_res = false;
                    let mut pend_inj: Option<(usize, usize)> = None;
                    loop {
                        let drafts: Vec<i32> = if self.use_suffix
                            && let Some(d) = q4_suffix_draft(&hist, kc, if self.df.is_some() || self.m.mtp.is_some() { 5 } else { 3 })
                        {
                            if let Some((ip, ik)) = pend_inj.take()
                                && let Some(df) = self.df.as_mut()
                            {
                                df.inject(&mut self.e, ip, ik);
                            }
                            if self.df.is_none() && self.m.mtp.is_some() {
                                self.e.mtp_advance(&self.m, &mtp_toks, mtp_pos, from_res);
                            }
                            d
                        } else if let Some(df) = self.df.as_mut() {
                            let (ip, ik) = pend_inj.take().unwrap_or((0, 0));
                            df.inject_and_draft(&self.m, &mut self.e, ip, ik, x, pos, kc)
                        } else if self.m.mtp.is_some() {
                            self.e.draft(&self.m, &mtp_toks, mtp_pos, kc, from_res, self.draft_conf)
                        } else {
                            Vec::new()
                        };
                        let kd = drafts.len();
                        if kd == 0 {
                            let nlg = self.forward_chunks(&[x], pos);
                            self.toks.push(x);
                            pos += 1;
                            st.spec_steps += 1;
                            let next = q4_argmax(&nlg[..nv]);
                            self.last_logits = nlg;
                            if is_stop(next) {
                                break;
                            }
                            st.completion_tokens += 1;
                            keep_going = on_token(next, &self.last_logits[..nv]);
                            hist.push(next);
                            if !keep_going || st.completion_tokens == max_new {
                                if st.completion_tokens == max_new && keep_going {
                                    st.finish = "length".to_string();
                                }
                                let tail = self.forward_chunks(&[next], pos);
                                self.toks.push(next);
                                self.last_logits = tail;
                                break;
                            }
                            x = next;
                            mtp_toks = vec![x];
                            mtp_pos = pos;
                            from_res = false;
                            kc = k;
                            continue;
                        }
                        let mut batch = vec![x];
                        batch.extend_from_slice(&drafts);
                        let vlg = self.e.verify(&self.m, &batch, pos);
                        let mut a = 0usize;
                        while a < kd && q4_argmax(&vlg[a * nv..(a + 1) * nv]) == drafts[a] {
                            a += 1;
                        }
                        let bonus = q4_argmax(&vlg[a * nv..(a + 1) * nv]);
                        let mut cand = drafts[..a].to_vec();
                        cand.push(bonus);
                        let mut emit_n = 0usize;
                        let mut hit_stop_or_cancel = false;
                        let mut hit_len = false;
                        for (idx, &tok_id) in cand.iter().enumerate() {
                            if is_stop(tok_id) {
                                hit_stop_or_cancel = true;
                                break;
                            }
                            if st.completion_tokens >= max_new {
                                hit_len = true;
                                break;
                            }
                            st.completion_tokens += 1;
                            emit_n += 1;
                            hist.push(tok_id);
                            if !on_token(tok_id, &vlg[idx * nv..(idx + 1) * nv]) {
                                hit_stop_or_cancel = true;
                                break;
                            }
                        }
                        st.spec_steps += 1;
                        st.draft_proposed += kd;
                        st.draft_accepted += a.min(emit_n);
                        let keep = 1 + emit_n.min(a);
                        self.e.commit(&self.m, keep);
                        let p0 = pos;
                        self.toks.extend_from_slice(&batch[..keep]);
                        pos += keep;
                        self.last_logits = vlg[(keep - 1) * nv..keep * nv].to_vec();
                        if hit_stop_or_cancel || emit_n < cand.len() {
                            if let Some(df) = self.df.as_mut() {
                                df.inject(&mut self.e, p0, keep);
                            }
                            if hit_len {
                                st.finish = "length".to_string();
                            }
                            break;
                        }
                        if st.completion_tokens == max_new {
                            if let Some(df) = self.df.as_mut() {
                                df.inject(&mut self.e, p0, keep);
                            }
                            st.finish = "length".to_string();
                            let tail = self.forward_chunks(&[bonus], pos);
                            self.toks.push(bonus);
                            self.last_logits = tail;
                            break;
                        }
                        if self.df.is_some() {
                            pend_inj = Some((p0, keep));
                        }
                        x = bonus;
                        kc = if self.df.is_some() && !self.e.is_streaming() {
                            if a == kd { (kd + 1).min(k) } else { (a + 1).clamp(3.min(k), k) }
                        } else if a == kd {
                            (kd + 1).min(k)
                        } else {
                            (a + 1).min(k)
                        };
                        mtp_toks = cand;
                        mtp_pos = p0 + 1;
                        from_res = true;
                    }
                }
            }
        }

        st.t_prompt = t1 - t0;
        st.t_gen = now_s() - t1;
        let pps = (st.prompt_tokens - st.cached_tokens) as f64 / st.t_prompt.max(1e-9);
        let gps = st.completion_tokens as f64 / st.t_gen.max(1e-9);
        if st.spec_steps > 0 {
            eprintln!(
                "[request] prompt {} tok ({} cached), {:.1} tok/s | gen {} tok, {:.2} tok/s (spec {:.2} tok/step, {:.1}% acc) | {}",
                st.prompt_tokens,
                st.cached_tokens,
                pps,
                st.completion_tokens,
                gps,
                (st.draft_accepted + st.spec_steps) as f64 / st.spec_steps as f64,
                100.0 * st.draft_accepted as f64 / st.draft_proposed.max(1) as f64,
                st.finish
            );
        } else {
            eprintln!(
                "[request] prompt {} tok ({} cached), {:.1} tok/s | gen {} tok, {:.2} tok/s | {}",
                st.prompt_tokens, st.cached_tokens, pps, st.completion_tokens, gps, st.finish
            );
        }
        st
    }
}

enum Session {
    Inkling(Box<InklingSession>),
    Qwen4(Box<Q4Session>),
}

impl Session {
    fn check_idle(&mut self, timeout_s: i32) {
        if let Session::Inkling(s) = self {
            s.check_idle(timeout_s);
        }
    }

    fn warmup(&mut self) {
        if let Session::Inkling(s) = self {
            s.warmup();
        }
    }

    fn generate<F: FnMut(i32, &[f32]) -> bool>(&mut self, ids: &[i32], g: &GenParams, on_token: F) -> GenStats {
        match self {
            Session::Inkling(s) => s.generate(ids, g, on_token),
            Session::Qwen4(s) => s.generate(ids, g, on_token),
        }
    }
}
// Holds back content that could be the start of a stop sequence; reports a match.
struct StopFilter {
    stops: Vec<String>,
    hold: usize,
    buf: Vec<u8>,
}

impl StopFilter {
    fn new(s: &[String]) -> Self {
        let hold = s.iter().map(|x| x.len().saturating_sub(1)).max().unwrap_or(0);
        Self { stops: s.to_vec(), hold, buf: Vec::new() }
    }

    // returns releasable text; sets hit when a stop sequence completed (text before it is released)
    fn push(&mut self, text: &[u8], hit: &mut bool) -> Vec<u8> {
        self.buf.extend_from_slice(text);
        for s in &self.stops {
            if let Some(p) = find_bytes(&self.buf, s.as_bytes()) {
                *hit = true;
                let out = self.buf[..p].to_vec();
                self.buf.clear();
                return out;
            }
        }
        if self.buf.len() <= self.hold {
            return Vec::new();
        }
        let mut cut = self.buf.len() - self.hold;
        if cut < self.buf.len() {
            while cut > 0 && (self.buf[cut] & 0xC0) == 0x80 {
                cut -= 1; // keep UTF-8 characters whole
            }
        }
        self.buf.drain(..cut).collect()
    }

    fn flush(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }
}

fn find_bytes(h: &[u8], n: &[u8]) -> Option<usize> {
    if n.is_empty() {
        return Some(0);
    }
    h.windows(n.len()).position(|w| w == n)
}

fn lossy(b: Vec<u8>) -> String {
    match String::from_utf8(b) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

enum ReqError {
    Bad(String),
    Server(String),
}

type ReqResult<T> = Result<T, ReqError>;

fn bad<T>(msg: impl Into<String>) -> ReqResult<T> {
    Err(ReqError::Bad(msg.into()))
}

fn error_body(msg: &str, ty: &str) -> Value {
    json!({"error": {"message": msg, "type": ty, "param": null, "code": null}})
}

fn type_err(key: &str) -> ReqError {
    ReqError::Bad(format!("invalid type for '{key}'"))
}

fn field<'a>(b: &'a Value, key: &str) -> Option<&'a Value> {
    b.get(key).filter(|v| !v.is_null())
}

fn opt_i64(b: &Value, key: &str, def: i64) -> ReqResult<i64> {
    match field(b, key) {
        None => Ok(def),
        Some(Value::Bool(x)) => Ok(*x as i64),
        Some(Value::Number(n)) => {
            Ok(n.as_i64().or_else(|| n.as_u64().map(|u| u as i64)).unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64))
        }
        Some(_) => Err(type_err(key)),
    }
}

fn opt_u64(b: &Value, key: &str, def: u64) -> ReqResult<u64> {
    match field(b, key) {
        None => Ok(def),
        Some(Value::Bool(x)) => Ok(*x as u64),
        Some(Value::Number(n)) => {
            Ok(n.as_u64().or_else(|| n.as_i64().map(|i| i as u64)).unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as u64))
        }
        Some(_) => Err(type_err(key)),
    }
}

fn opt_f32(b: &Value, key: &str, def: f32) -> ReqResult<f32> {
    match field(b, key) {
        None => Ok(def),
        Some(Value::Bool(x)) => Ok(*x as i32 as f32),
        Some(Value::Number(n)) => Ok(n.as_f64().unwrap_or(0.0) as f32),
        Some(_) => Err(type_err(key)),
    }
}

fn opt_bool(b: &Value, key: &str, def: bool) -> ReqResult<bool> {
    match field(b, key) {
        None => Ok(def),
        Some(Value::Bool(x)) => Ok(*x),
        Some(_) => Err(type_err(key)),
    }
}

fn parse_gen(b: &Value, o: &ServerOptions, prompt_len: usize, n_ctx: usize) -> ReqResult<GenParams> {
    if opt_i64(b, "n", 1)? != 1 {
        return bad("only n = 1 is supported");
    }
    let room = n_ctx as i64 - prompt_len as i64;
    let mut mt = if o.max_tokens > 0 { o.max_tokens as i64 } else { room };
    mt = opt_i64(b, "max_tokens", mt)?;
    mt = opt_i64(b, "max_completion_tokens", mt)?;
    if mt < 1 {
        return bad("max_tokens must be >= 1");
    }
    let mut sp = o.sp;
    sp.temp = opt_f32(b, "temperature", sp.temp)?;
    sp.top_p = opt_f32(b, "top_p", sp.top_p)?;
    sp.top_k = opt_i64(b, "top_k", sp.top_k as i64)? as i32;
    sp.min_p = opt_f32(b, "min_p", sp.min_p)?;
    sp.seed = if field(b, "seed").is_some() { opt_u64(b, "seed", 0)? } else { random_seed() };
    let mut stop = Vec::new();
    if let Some(s) = field(b, "stop") {
        match s {
            Value::String(x) => stop.push(x.clone()),
            Value::Array(a) => {
                for x in a {
                    let Some(x) = x.as_str() else { return bad("stop entries must be strings") };
                    if !x.is_empty() {
                        stop.push(x.to_string());
                    }
                }
            }
            _ => return bad("stop must be a string or an array of strings"),
        }
    }
    Ok(GenParams { max_tokens: mt.min(room).max(0) as usize, sp, stop })
}

fn usage_json(st: &GenStats) -> Value {
    json!({
        "prompt_tokens": st.prompt_tokens,
        "completion_tokens": st.completion_tokens,
        "total_tokens": st.prompt_tokens + st.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": st.cached_tokens}
    })
}

fn sse(j: &Value) -> String {
    format!("data: {}\n\n", dump(j))
}

fn parse_body(body: &str) -> ReqResult<Value> {
    serde_json::from_str(body).map_err(|e| ReqError::Bad(format!("invalid JSON: {e}")))
}

fn lock_session(s: &Mutex<Session>) -> std::sync::MutexGuard<'_, Session> {
    s.lock().unwrap_or_else(|p| p.into_inner())
}

// ---- HTTP plumbing --------------------------------------------------------------------------------

const CORS: [(&str, &str); 3] = [
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
    ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
];

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("valid header")
}

fn cors_headers() -> Vec<Header> {
    CORS.iter().map(|(k, v)| header(k, v)).collect()
}

/// Write side of a streamed response: returns false once the client has gone away.
struct SseSink {
    tx: mpsc::Sender<Vec<u8>>,
}

impl SseSink {
    fn write(&self, s: &str) -> bool {
        self.tx.send(s.as_bytes().to_vec()).is_ok()
    }
}

enum Reply {
    Json(u16, String),
    Empty(u16),
    /// SSE body produced by the boxed closure on a worker thread
    Stream(Box<dyn FnOnce(SseSink) + Send>),
}

fn respond(req: Request, reply: Reply) {
    let _ = match reply {
        Reply::Json(status, body) => {
            let mut h = cors_headers();
            h.push(header("Content-Type", "application/json"));
            let len = body.len();
            req.respond(Response::new(StatusCode(status), h, std::io::Cursor::new(body.into_bytes()), Some(len), None))
        }
        Reply::Empty(status) => req.respond(Response::new(StatusCode(status), cors_headers(), std::io::empty(), Some(0), None)),
        Reply::Stream(gen_fn) => return respond_stream(req, gen_fn),
    };
}

/// Streams SSE with chunked transfer encoding, flushing every event as soon as it is produced. tiny_http's own
/// `Response` path buffers chunked bodies, so the head and chunks are written directly on the connection.
fn respond_stream(req: Request, gen_fn: Box<dyn FnOnce(SseSink) + Send>) {
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let worker = thread::spawn(move || gen_fn(SseSink { tx }));
    let mut w = req.into_writer();
    let mut head = String::from("HTTP/1.1 200 OK\r\n");
    for (k, v) in CORS {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
    let mut ok = w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_ok();
    while ok {
        let Ok(chunk) = rx.recv() else { break };
        if chunk.is_empty() {
            continue;
        }
        ok = write!(w, "{:x}\r\n", chunk.len())
            .and_then(|_| w.write_all(&chunk))
            .and_then(|_| w.write_all(b"\r\n"))
            .and_then(|_| w.flush())
            .is_ok();
    }
    if ok {
        let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
    }
    // dropping the receiver makes the generation loop notice a vanished client
    drop(rx);
    drop(w);
    let _ = worker.join();
}

// ---- request handlers -----------------------------------------------------------------------------

struct Ctx {
    session: Arc<Mutex<Session>>,
    tok: Arc<Tokenizer>,
    opt: ServerOptions,
    n_ctx: usize,
    n_vocab: usize,
    arch: Arch,
    compact_think: bool,
}

fn render_qwen4_chat(messages: &Value, think: bool, compact_think: bool) -> ReqResult<String> {
    let Some(arr) = messages.as_array() else {
        return bad("'messages' must be an array");
    };
    let mut out = String::new();
    for (idx, m) in arr.iter().enumerate() {
        let role = m.get("role").and_then(|v| v.as_str()).ok_or_else(|| ReqError::Bad("message missing 'role'".into()))?;
        let content = match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            Some(Value::Null) | None => String::new(),
            _ => return bad("message 'content' must be string or array"),
        };
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>"));
    }
    if !out.is_empty() {
        out.push('\n');
    }
    match (think, compact_think) {
        (true, true) => out.push_str("<|im_start|>assistant\n<think>"),
        (false, true) => out.push_str("<|im_start|>assistant\n<think></think>"),
        (true, false) => out.push_str("<|im_start|>assistant\n<think>\n"),
        (false, false) => out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    }
    Ok(out)
}

// chat request -> (prompt text, opened_think_block)
fn chat_prompt(ctx: &Ctx, b: &Value) -> ReqResult<(String, bool)> {
    let mut effort = ctx.opt.effort;
    let ce = |e: crate::chat::ChatError| ReqError::Bad(e.0);
    if let Some(v) = b.get("reasoning_effort") {
        effort = parse_effort(v).map_err(ce)?;
    } else if let Some(r) = b.get("reasoning").filter(|r| r.is_object())
        && let Some(v) = r.get("effort")
    {
        effort = parse_effort(v).map_err(ce)?;
    }
    let messages = b.get("messages").cloned().unwrap_or(Value::Null);
    if ctx.arch == Arch::Qwen4Exp {
        let think = effort > 0.0;
        return Ok((render_qwen4_chat(&messages, think, ctx.compact_think)?, think));
    }
    let tools = b.get("tools").cloned().unwrap_or(Value::Null);
    Ok((render_chat(&messages, &tools, effort).map_err(ce)?, false))
}

struct ChatAcc {
    want_lp: bool,
    stops: StopFilter,
    stop_hit: bool,
    alive: bool,
    pending_lp: Vec<Value>,
    content: String,
    reasoning: String,
    calls: Vec<Value>,
    lp_all: Vec<Value>,
}

impl ChatAcc {
    fn handle(&mut self, d: OutputDelta, fin: bool, lp_entry: Option<Value>, emit: &mut dyn FnMut(&Value, &Value) -> bool) {
        let mut delta = Map::new();
        if !d.reasoning.is_empty() {
            self.reasoning.push_str(&d.reasoning);
            delta.insert("reasoning_content".into(), Value::String(d.reasoning));
        }
        let mut text = if self.stop_hit { Vec::new() } else { self.stops.push(d.content.as_bytes(), &mut self.stop_hit) };
        if fin && !self.stop_hit {
            text.extend(self.stops.flush());
        }
        if !text.is_empty() {
            let text = lossy(text);
            self.content.push_str(&text);
            delta.insert("content".into(), Value::String(text));
        }
        if let Some(e) = lp_entry
            && !self.stop_hit
        {
            self.lp_all.push(e.clone());
            self.pending_lp.push(e);
        }
        for c in d.calls {
            let tc = json!({
                "index": self.calls.len(),
                "id": random_id("call_"),
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments}
            });
            self.calls.push(tc.clone());
            delta.entry("tool_calls").or_insert_with(|| Value::Array(Vec::new())).as_array_mut().unwrap().push(tc);
        }
        if !delta.is_empty() || (fin && !self.pending_lp.is_empty()) {
            let mut lp_chunk = Value::Null;
            if self.want_lp && !self.pending_lp.is_empty() {
                lp_chunk = json!({"content": std::mem::take(&mut self.pending_lp)});
            }
            self.alive = emit(&Value::Object(delta), &lp_chunk) && self.alive;
        }
    }
}

struct Q4OutputParser<'a> {
    tok: &'a Tokenizer,
    end_think: i32,
    in_think: bool,
    trim_after_think: bool,
    pending: Vec<u8>,
}

impl<'a> Q4OutputParser<'a> {
    fn new(tok: &'a Tokenizer, in_think: bool) -> Self {
        Self { tok, end_think: tok.find("</think>"), in_think, trim_after_think: false, pending: Vec::new() }
    }

    fn push(&mut self, t: i32) -> OutputDelta {
        if self.in_think && self.end_think >= 0 && t == self.end_think {
            let mut d = OutputDelta::default();
            if !self.pending.is_empty() {
                d.reasoning = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
            }
            self.in_think = false;
            self.trim_after_think = true;
            return d;
        }
        self.pending.extend_from_slice(self.tok.decode(t).as_bytes());
        let mut s = take_utf8(&mut self.pending);
        if self.trim_after_think && !s.is_empty() {
            s = s.trim_start_matches('\n').to_string();
            if !s.is_empty() {
                self.trim_after_think = false;
            }
        }
        if self.in_think {
            OutputDelta { reasoning: s, ..Default::default() }
        } else {
            OutputDelta { content: s, content_token: true, ..Default::default() }
        }
    }

    fn flush(&mut self) -> OutputDelta {
        if self.pending.is_empty() {
            return OutputDelta::default();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        if self.in_think {
            OutputDelta { reasoning: s, ..Default::default() }
        } else {
            OutputDelta { content: s, content_token: true, ..Default::default() }
        }
    }
}

struct ChatJob {
    session: Arc<Mutex<Session>>,
    tok: Arc<Tokenizer>,
    ids: Vec<i32>,
    g: GenParams,
    want_lp: bool,
    top_lp: usize,
    n_vocab: usize,
    arch: Arch,
    think: bool,
}

impl ChatJob {
    // runs the request; emit(delta, logprobs) streams a chunk (returns false if the client went away)
    fn run(&self, emit: &mut dyn FnMut(&Value, &Value) -> bool) -> (GenStats, ChatAcc) {
        let mut s = lock_session(&self.session);
        let mut acc = ChatAcc {
            want_lp: self.want_lp,
            stops: StopFilter::new(&self.g.stop),
            stop_hit: false,
            alive: true,
            pending_lp: Vec::new(),
            content: String::new(),
            reasoning: String::new(),
            calls: Vec::new(),
            lp_all: Vec::new(),
        };
        let mut st = if self.arch == Arch::Qwen4Exp {
            let mut parser = Q4OutputParser::new(&self.tok, self.think);
            let st = s.generate(&self.ids, &self.g, |t, lg| {
                let d = parser.push(t);
                let lp = (self.want_lp && d.content_token && !acc.stop_hit)
                    .then(|| chat_logprob_entry(&self.tok, lg, self.n_vocab, t, self.top_lp));
                acc.handle(d, false, lp, emit);
                acc.alive && !acc.stop_hit
            });
            acc.handle(parser.flush(), true, None, emit);
            st
        } else {
            let mut parser = OutputParser::new(&self.tok);
            let st = s.generate(&self.ids, &self.g, |t, lg| {
                let d = parser.push(t);
                let lp = (self.want_lp && d.content_token && !acc.stop_hit)
                    .then(|| chat_logprob_entry(&self.tok, lg, self.n_vocab, t, self.top_lp));
                acc.handle(d, false, lp, emit);
                acc.alive && !acc.stop_hit
            });
            acc.handle(parser.flush(), true, None, emit);
            st
        };
        if !acc.calls.is_empty() {
            st.finish = "tool_calls".to_string();
        }
        (st, acc)
    }
}

fn handle_chat(ctx: &Ctx, body: &str) -> ReqResult<Reply> {
    let b = parse_body(body)?;
    let (prompt, think) = chat_prompt(ctx, &b)?;
    let ids = ctx.tok.encode(&prompt, true);
    if ids.len() >= ctx.n_ctx {
        return bad(format!("prompt is {} tokens; context is {}", ids.len(), ctx.n_ctx));
    }
    let g = parse_gen(&b, &ctx.opt, ids.len(), ctx.n_ctx)?;
    let stream = opt_bool(&b, "stream", false)?;
    let want_lp = opt_bool(&b, "logprobs", false)?;
    let mut top_lp = 0i64;
    if field(&b, "top_logprobs").is_some() {
        top_lp = opt_i64(&b, "top_logprobs", 0)?;
        if !want_lp {
            return bad("'top_logprobs' requires 'logprobs: true'");
        }
        if !(0..=20).contains(&top_lp) {
            return bad("'top_logprobs' must be between 0 and 20");
        }
    }
    let usage_chunk = stream && match b.get("stream_options") {
        Some(so) => opt_bool(so, "include_usage", false)?,
        None => false,
    };
    let id = random_id("chatcmpl-");
    let created = unix_now_s();
    let model_id = ctx.opt.model_id.clone();
    let job = ChatJob {
        session: ctx.session.clone(),
        tok: ctx.tok.clone(),
        ids,
        g,
        want_lp,
        top_lp: top_lp as usize,
        n_vocab: ctx.n_vocab,
        arch: ctx.arch,
        think,
    };

    if !stream {
        let (st, acc) = job.run(&mut |_, _| true);
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(acc.content));
        if !acc.reasoning.is_empty() {
            msg.insert("reasoning_content".into(), json!(acc.reasoning));
        }
        if !acc.calls.is_empty() {
            let mut calls = acc.calls;
            for c in calls.iter_mut() {
                if let Some(o) = c.as_object_mut() {
                    o.shift_remove("index"); // index belongs to stream deltas only
                }
            }
            msg.insert("tool_calls".into(), Value::Array(calls));
        }
        let lp_obj = if want_lp { json!({"content": acc.lp_all}) } else { Value::Null };
        let j = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "message": Value::Object(msg), "logprobs": lp_obj, "finish_reason": st.finish}],
            "usage": usage_json(&st)
        });
        return Ok(Reply::Json(200, dump(&j)));
    }
    Ok(Reply::Stream(Box::new(move |sink: SseSink| {
        let chunk = |delta: &Value, lp: &Value, finish: &Value| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                "choices": [{"index": 0, "delta": delta, "logprobs": lp, "finish_reason": finish}]
            })
        };
        let mut alive = sink.write(&sse(&chunk(&json!({"role": "assistant", "content": ""}), &Value::Null, &Value::Null)));
        let (st, _) = job.run(&mut |d, lp| {
            alive = alive && sink.write(&sse(&chunk(d, lp, &Value::Null)));
            alive
        });
        if alive {
            sink.write(&sse(&chunk(&json!({}), &Value::Null, &json!(st.finish))));
            if usage_chunk {
                sink.write(&sse(&json!({
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [], "usage": usage_json(&st)
                })));
            }
            sink.write("data: [DONE]\n\n");
        }
    })))
}

#[derive(Default)]
struct CmplLp {
    tokens: Vec<Value>,
    token_logprobs: Vec<Value>,
    top_logprobs: Vec<Value>,
    text_offset: Vec<Value>,
}

impl CmplLp {
    fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    fn to_json(&self) -> Value {
        json!({
            "tokens": self.tokens, "token_logprobs": self.token_logprobs,
            "top_logprobs": self.top_logprobs, "text_offset": self.text_offset
        })
    }
    fn push(&mut self, piece: &str, lp: f32, top: &Value, off: usize) {
        self.tokens.push(json!(piece));
        self.token_logprobs.push(json!(lp));
        self.top_logprobs.push(top.clone());
        self.text_offset.push(json!(off));
    }
    fn clear(&mut self) {
        *self = Self::default();
    }
}

struct CmplJob {
    session: Arc<Mutex<Session>>,
    tok: Arc<Tokenizer>,
    ids: Vec<i32>,
    g: GenParams,
    top_lp: i64,
    n_vocab: usize,
}

impl CmplJob {
    fn run(&self, emit: &mut dyn FnMut(&str, &Value) -> bool) -> (GenStats, String, CmplLp) {
        let mut s = lock_session(&self.session);
        let mut stops = StopFilter::new(&self.g.stop);
        let mut pending: Vec<u8> = Vec::new();
        let (mut stop_hit, mut alive) = (false, true);
        let mut tok_off = 0usize;
        let mut pending_lp = CmplLp::default();
        let mut lp_all = CmplLp::default();
        let mut text = String::new();
        let mut top = Vec::new();
        let top_lp = self.top_lp;
        let lp_chunk = |p: &mut CmplLp| {
            let v = if top_lp >= 0 && !p.is_empty() { p.to_json() } else { Value::Null };
            p.clear();
            v
        };
        let st = s.generate(&self.ids, &self.g, |t, lg| {
            let piece_b = self.tok.decode_bytes(t);
            let this_off = tok_off;
            tok_off += piece_b.len();
            pending.extend_from_slice(&piece_b);
            let chunk = take_utf8(&mut pending);
            let out = lossy(stops.push(chunk.as_bytes(), &mut stop_hit));
            if top_lp >= 0 && !stop_hit {
                let lp = compute_logprob(lg, self.n_vocab, t, top_lp as usize, &mut top);
                let mut top_map = Map::new();
                for &(tlp, tid) in &top {
                    top_map.insert(self.tok.decode(tid), json!(tlp));
                }
                let top_map = Value::Object(top_map);
                let piece = String::from_utf8_lossy(&piece_b);
                lp_all.push(&piece, lp, &top_map, this_off);
                pending_lp.push(&piece, lp, &top_map, this_off);
            }
            if !out.is_empty() {
                text.push_str(&out);
                let lpc = lp_chunk(&mut pending_lp);
                alive = emit(&out, &lpc) && alive;
            }
            alive && !stop_hit
        });
        if !stop_hit {
            let mut out = stops.push(&pending, &mut stop_hit);
            if !stop_hit {
                out.extend(stops.flush());
            }
            if !out.is_empty() || !pending_lp.is_empty() {
                let out = lossy(out);
                text.push_str(&out);
                let lpc = lp_chunk(&mut pending_lp);
                emit(&out, &lpc);
            }
        }
        (st, text, lp_all)
    }
}

fn handle_completions(ctx: &Ctx, body: &str) -> ReqResult<Reply> {
    let b = parse_body(body)?;
    let p = b.get("prompt").cloned().unwrap_or(Value::Null);
    let ids: Vec<i32> = match &p {
        Value::String(s) => ctx.tok.encode(s, true),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => ctx.tok.encode(a[0].as_str().unwrap_or(""), true),
        Value::Array(a) if !a.is_empty() && (a[0].is_i64() || a[0].is_u64()) => {
            let mut ids = Vec::with_capacity(a.len());
            for x in a {
                let t = match x {
                    Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(i64::MAX),
                    Value::Bool(v) => *v as i64,
                    _ => return bad(format!("invalid JSON: type must be number, but is {}", json_type_name(x))),
                };
                let t = t as i32;
                if t < 0 || t as usize >= ctx.n_vocab {
                    return bad("token id out of range");
                }
                ids.push(t);
            }
            ids
        }
        _ => return bad("prompt must be a string, a one-element array of strings, or an array of token ids"),
    };
    if ids.is_empty() {
        return bad("empty prompt");
    }
    if ids.len() >= ctx.n_ctx {
        return bad("prompt longer than the context");
    }
    let g = parse_gen(&b, &ctx.opt, ids.len(), ctx.n_ctx)?;
    let stream = opt_bool(&b, "stream", false)?;
    let mut top_lp = -1i64;
    if let Some(l) = field(&b, "logprobs") {
        top_lp = match l {
            Value::Bool(v) => {
                if *v {
                    0
                } else {
                    -1
                }
            }
            _ => opt_i64(&b, "logprobs", -1)?,
        };
        if !(-1..=20).contains(&top_lp) {
            return bad("'logprobs' must be between 0 and 20");
        }
    }
    let id = random_id("cmpl-");
    let created = unix_now_s();
    let model_id = ctx.opt.model_id.clone();
    let job = CmplJob { session: ctx.session.clone(), tok: ctx.tok.clone(), ids, g, top_lp, n_vocab: ctx.n_vocab };
    let body_of = move |choice: Value| {
        json!({"id": id, "object": "text_completion", "created": created, "model": model_id, "choices": [choice]})
    };
    if !stream {
        let (st, text, lp_all) = job.run(&mut |_, _| true);
        let lp_obj = if top_lp >= 0 { lp_all.to_json() } else { Value::Null };
        let mut j = body_of(json!({"index": 0, "text": text, "logprobs": lp_obj, "finish_reason": st.finish}));
        j["usage"] = usage_json(&st);
        return Ok(Reply::Json(200, dump(&j)));
    }
    Ok(Reply::Stream(Box::new(move |sink: SseSink| {
        let mut alive = true;
        let (st, _, _) = job.run(&mut |t, lp| {
            alive = alive && sink.write(&sse(&body_of(json!({"index": 0, "text": t, "logprobs": lp, "finish_reason": null}))));
            alive
        });
        if alive {
            sink.write(&sse(&body_of(json!({"index": 0, "text": "", "logprobs": null, "finish_reason": st.finish}))));
            sink.write("data: [DONE]\n\n");
        }
    })))
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn route(ctx: &Ctx, method: &Method, path: &str, body: &str) -> ReqResult<Reply> {
    match (method, path) {
        (Method::Options, _) => Ok(Reply::Empty(204)),
        (Method::Get, "/health") => Ok(Reply::Json(200, "{\"status\":\"ok\"}".to_string())),
        (Method::Get, "/v1/models") => {
            let j = json!({
                "object": "list",
                "data": [{"id": ctx.opt.model_id, "object": "model", "created": 0, "owned_by": "local"}]
            });
            Ok(Reply::Json(200, dump(&j)))
        }
        // llama.cpp's helper endpoint: the rendered prompt of a chat request
        (Method::Post, "/apply-template") => {
            let b = parse_body(body)?;
            Ok(Reply::Json(200, dump(&json!({"prompt": chat_prompt(ctx, &b)?}))))
        }
        (Method::Post, "/v1/chat/completions") => handle_chat(ctx, body),
        (Method::Post, "/v1/completions") => handle_completions(ctx, body),
        _ => Ok(Reply::Empty(404)),
    }
}

fn handle_request(ctx: &Ctx, mut req: Request) {
    let method = req.method().clone();
    let path = req.url().split('?').next().unwrap_or("").to_string();
    let mut body = String::new();
    let reply = match req.as_reader().read_to_string(&mut body) {
        Err(e) => Err(ReqError::Bad(format!("invalid JSON: {e}"))),
        Ok(_) => {
            let ctx_ref = ctx;
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| route(ctx_ref, &method, &path, &body)))
                .unwrap_or_else(|p| {
                    let msg = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "internal error".to_string());
                    Err(ReqError::Server(msg))
                })
        }
    };
    let reply = match reply {
        Ok(r) => r,
        Err(ReqError::Bad(m)) => Reply::Json(400, dump(&error_body(&m, "invalid_request_error"))),
        Err(ReqError::Server(m)) => Reply::Json(500, dump(&error_body(&m, "server_error"))),
    };
    respond(req, reply);
}

fn serve_loop(
    session: Arc<Mutex<Session>>,
    tok: Arc<Tokenizer>,
    opt: ServerOptions,
    n_ctx: usize,
    n_vocab: usize,
    arch: Arch,
    compact_think: bool,
    idle_s: i32,
) -> i32 {
    let addr = format!("{}:{}", opt.host, opt.port);
    let server = match tiny_http::Server::http(&addr) {
        Ok(s) => Arc::new(s),
        Err(_) => die!("cannot listen on {}:{}", opt.host, opt.port),
    };
    if idle_s > 0 {
        eprintln!(
            "listening on http://{}:{} (model id '{}', idle expert unload {}s)",
            opt.host, opt.port, opt.model_id, idle_s
        );
    } else {
        eprintln!("listening on http://{}:{} (model id '{}')", opt.host, opt.port, opt.model_id);
    }

    let wd_state = Arc::new((Mutex::new(false), Condvar::new()));
    let wd = (idle_s > 0).then(|| {
        let wd_state = wd_state.clone();
        let session = session.clone();
        thread::spawn(move || {
            let (mu, cv) = &*wd_state;
            let mut stop = mu.lock().unwrap_or_else(|p| p.into_inner());
            while !*stop {
                stop = cv.wait_timeout_while(stop, Duration::from_secs(1), |s| !*s).unwrap_or_else(|p| p.into_inner()).0;
                if *stop {
                    break;
                }
                if let Ok(mut s) = session.try_lock() {
                    s.check_idle(idle_s);
                }
            }
        })
    });

    let ctx = Arc::new(Ctx { session, tok, opt, n_ctx, n_vocab, arch, compact_think });
    for req in server.incoming_requests() {
        let ctx = ctx.clone();
        thread::spawn(move || handle_request(&ctx, req));
    }

    if let Some(wd) = wd {
        *wd_state.0.lock().unwrap_or_else(|p| p.into_inner()) = true;
        wd_state.1.notify_all();
        let _ = wd.join();
    }
    0
}

pub fn run_server(
    m: Model,
    e: Engine,
    tok: Tokenizer,
    opt: ServerOptions,
    draft: Option<Dspark>,
    dflash: Option<DFlash>,
) -> i32 {
    let ckpt_bytes = e.state_bytes()
        + draft.as_ref().map_or(0, |d| d.state_bytes())
        + dflash.as_ref().map_or(0, |df| df.state_bytes());
    let n_ctx = e.n_ctx;
    let n_vocab = m.hp.n_vocab;
    let has_streamed = m.has_streamed();
    let tok = Arc::new(tok);
    let suffix = (opt.suffix && draft.is_none() && dflash.is_none()).then(|| SuffixProposer::new(opt.draft_n));
    let session = Arc::new(Mutex::new(Session::Inkling(Box::new(InklingSession::new(
        m,
        e,
        draft,
        dflash,
        suffix,
        opt.draft_n,
        tok.clone(),
        opt.cache_slots,
    )))));
    eprintln!(
        "prompt cache: {} checkpoint slot(s) x {:.0} MiB (allocated on first use)",
        opt.cache_slots,
        ckpt_bytes as f64 / 1048576.0
    );
    if opt.warmup {
        eprint!("warming up...");
        let _ = std::io::stderr().flush();
        let t0 = now_s();
        lock_session(&session).warmup();
        eprintln!(" done ({:.2} s)", now_s() - t0);
    }
    let idle_s = if opt.idle_unload_s >= 0 { opt.idle_unload_s } else if has_streamed { 300 } else { 0 };
    serve_loop(session, tok, opt, n_ctx, n_vocab, Arch::Inkling2Loop, false, idle_s)
}

pub fn run_server_qwen4(
    m: Q4Model,
    e: Q4Engine,
    dflash: Option<Q4DFlash>,
    tok: Tokenizer,
    opt: ServerOptions,
    qcfg: Q4ServerConfig,
) -> i32 {
    let n_ctx = e.n_ctx;
    let n_vocab = m.hp.n_vocab;
    let compact_think = m.files[0].get_str("tokenizer.ggml.pre") == "qwen4";
    let tok = Arc::new(tok);
    let session = Arc::new(Mutex::new(Session::Qwen4(Box::new(Q4Session::new(m, e, dflash, &tok, qcfg)))));
    serve_loop(session, tok, opt, n_ctx, n_vocab, Arch::Qwen4Exp, compact_think, 0)
}

#[cfg(test)]
mod tests {
    use super::StopFilter;

    #[test]
    fn stop_filter_no_stops_and_utf8_split() {
        // hold == 0 (no stops): previously panicked indexing buf[buf.len()]
        let mut f = StopFilter::new(&[]);
        let mut hit = false;
        assert_eq!(f.push(b"hello", &mut hit), b"hello");
        assert!(!hit);

        // hold > 0 across multi-byte UTF-8 boundary
        let mut f = StopFilter::new(&["STOP".to_string()]);
        let out = f.push("a\u{1F600}b".as_bytes(), &mut hit);
        assert_eq!(out, b"a");
        assert!(!hit);
        let mut rest = f.push(b"ST", &mut hit);
        rest.extend(f.push(b"OPtail", &mut hit));
        assert!(hit);
        assert_eq!(rest, "\u{1F600}b".as_bytes());
    }
}
