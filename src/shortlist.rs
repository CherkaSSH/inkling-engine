//! Dynamic draft-vocabulary shortlist for the draft LM heads (Inkling and Qwen DFlash2, Qwen MTP).
//!
//! A draft step projects onto a compact copy of at most `limit` rows of its drafting head instead of the whole
//! vocabulary. Row `r` holds vocabulary ID `token(r)`; draft candidates are mapped back to vocabulary IDs before
//! the DFlash2 selector and before verification, and the target always verifies with its full head.
//!
//! Rows come from the current prompt (most recent IDs first, up to half the rows) and a frequency prior counted
//! from prompts, committed tokens and an optional seed corpus. A committed token that misses is inserted at once,
//! replacing the least recently used row. The rows on the GPU are refreshed lazily by the next draft step.
//!
//! Coverage guard: the shortlist drafts only while recent committed tokens were covered: no miss once at least
//! 32 were seen, at most one in the last 128. Four misses in the last 128 fall back to the full head until the
//! window is clean again; rows keep being learned meanwhile, so short prompts start on the full head.
use std::sync::Arc;

use crate::model::{GpuMat, mat_plane_sizes};
use crate::vk::{VkBuffer, VkContext};

/// Compute shader that copies head rows into the compact head (push constants: [`GatherPush`]).
pub const GATHER_SHADER: &str = "draft_gather_rows";
/// Smallest nonzero shortlist; smaller requests are raised to it.
pub const MIN_ROWS: usize = 256;

const NONE: u32 = u32::MAX;
/// committed tokens the coverage guard looks back on (one bit each in a u128)
const WINDOW: u32 = 128;
/// committed tokens seen before the shortlist may first draft
const MIN_SEEN: u32 = 32;
/// misses per WINDOW tokens allowed to start drafting from the shortlist, and misses that stop it
const ON_MISSES: u32 = 1;
const OFF_MISSES: u32 = 4;
/// rows needed to draft at all (the DFlash2 selector reads 16 candidates)
const MIN_ACTIVE_ROWS: usize = 16;
/// max workgroups of one gather dispatch (each strides over the remaining rows)
const MAX_GATHER_GROUPS: u32 = 65535;

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// CPU state of the shortlist: which vocabulary ID each compact row holds, and which rows the GPU still lacks.
#[derive(Default)]
pub struct Shortlist {
    n_vocab: usize,
    /// row capacity, 0 = off
    limit: usize,
    /// row -> vocabulary ID
    ids: Vec<u32>,
    /// row -> tick of its last use (LRU eviction)
    stamp: Vec<u64>,
    /// vocabulary ID -> row (NONE = absent); empty while off
    slot: Vec<u32>,
    /// vocabulary ID -> frequency prior (prompts, committed tokens, seed corpus); kept while off
    count: Vec<u32>,
    /// rows whose GPU copy is stale, each listed once in `pending`
    dirty: Vec<bool>,
    pending: Vec<u32>,
    tick: u64,
    /// bit i: the i-th most recent committed token missed
    misses: u128,
    /// committed tokens in the window (saturates at WINDOW)
    seen: u32,
    active: bool,
}

impl Shortlist {
    pub fn new(n_vocab: usize) -> Self {
        Self { n_vocab, ..Default::default() }
    }

    #[inline]
    fn valid(n_vocab: usize, t: i32) -> Option<usize> {
        usize::try_from(t).ok().filter(|&t| t < n_vocab)
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn rows(&self) -> usize {
        self.ids.len()
    }

    /// True when the next draft should use the shortlist instead of the full head.
    pub fn active(&self) -> bool {
        self.active
    }

    /// Vocabulary ID held by compact row `row`.
    #[inline]
    pub fn token(&self, row: u32) -> u32 {
        self.ids[row as usize]
    }

    /// Add tokens to the frequency prior only (e.g. a tokenized corpus); coverage is unaffected.
    pub fn seed(&mut self, tokens: &[i32]) {
        if self.count.is_empty() {
            self.count = vec![0; self.n_vocab];
        }
        for &t in tokens {
            if let Some(t) = Self::valid(self.n_vocab, t) {
                self.count[t] = self.count[t].saturating_add(1);
            }
        }
    }

    /// Start a request: `limit` rows (0 = off; raised to MIN_ROWS; >= n_vocab = off, the full head is no
    /// larger), refilled from `prompt` and the frequency prior. Rows that stay keep their GPU copy; a changed
    /// limit rebuilds every row and restarts the coverage window.
    pub fn set(&mut self, limit: usize, prompt: &[i32]) {
        let nv = self.n_vocab;
        let limit = if limit == 0 || limit >= nv { 0 } else { limit.max(MIN_ROWS) };
        if limit != self.limit {
            self.clear_rows();
            self.limit = limit;
        }
        if limit == 0 {
            self.slot = Vec::new();
            return;
        }
        if self.slot.is_empty() {
            self.slot = vec![NONE; nv];
        }
        self.seed(prompt);

        // wanted rows: recent prompt IDs (half the rows at most), the frequency prior, then older prompt IDs
        let mut chosen = vec![false; nv];
        let mut want: Vec<u32> = Vec::with_capacity(limit);
        let mut rev = prompt.iter().rev().filter_map(|&t| Self::valid(nv, t));
        let mut take_prompt = |want: &mut Vec<u32>, chosen: &mut [bool], upto: usize| {
            while want.len() < upto {
                let Some(t) = rev.next() else { break };
                if !chosen[t] {
                    chosen[t] = true;
                    want.push(t as u32);
                }
            }
        };
        take_prompt(&mut want, &mut chosen, limit / 2);
        let need = limit - want.len();
        let count = &self.count;
        let mut ranked: Vec<u32> = (0..nv as u32).filter(|&t| count[t as usize] > 0 && !chosen[t as usize]).collect();
        if ranked.len() > need {
            ranked.select_nth_unstable_by(need, |&a, &b| count[b as usize].cmp(&count[a as usize]).then(a.cmp(&b)));
            ranked.truncate(need);
        }
        for &t in &ranked {
            chosen[t as usize] = true;
        }
        want.extend_from_slice(&ranked);
        take_prompt(&mut want, &mut chosen, limit);

        // place missing wanted IDs: new rows while below the limit, then unwanted rows, oldest first
        self.tick += 1;
        let tick = self.tick;
        let mut free: Vec<u32> = (0..self.ids.len() as u32).filter(|&r| !chosen[self.ids[r as usize] as usize]).collect();
        free.sort_unstable_by_key(|&r| std::cmp::Reverse(self.stamp[r as usize]));
        for &t in &want {
            let cur = self.slot[t as usize];
            let r = match cur {
                NONE if self.ids.len() < limit => self.push_row(t),
                NONE => {
                    // wanted IDs <= limit, so the unwanted rows cover every missing one
                    let r = free.pop().expect("shortlist: free row");
                    self.replace_row(r as usize, t);
                    r as usize
                }
                r => r as usize,
            };
            self.stamp[r] = tick;
        }
        self.update_active();
    }

    /// Committed tokens (prompt excluded): update the prior and the coverage window, insert misses.
    pub fn observe(&mut self, tokens: &[i32]) {
        if self.limit == 0 {
            return;
        }
        for &t in tokens {
            let Some(t) = Self::valid(self.n_vocab, t) else { continue };
            self.count[t] = self.count[t].saturating_add(1);
            self.tick += 1;
            let r = self.slot[t];
            self.misses = (self.misses << 1) | u128::from(r == NONE);
            self.seen = (self.seen + 1).min(WINDOW);
            let r = if r == NONE { self.insert(t as u32) } else { r as usize };
            self.stamp[r] = self.tick;
        }
        self.update_active();
    }

    fn update_active(&mut self) {
        let m = self.misses.count_ones();
        self.active = if self.ids.len() < MIN_ACTIVE_ROWS {
            false
        } else if self.active {
            m < OFF_MISSES
        } else {
            self.seen >= MIN_SEEN && m * WINDOW <= ON_MISSES * self.seen
        };
    }

    fn insert(&mut self, t: u32) -> usize {
        if self.ids.len() < self.limit {
            return self.push_row(t);
        }
        let r = (0..self.ids.len()).min_by_key(|&r| self.stamp[r]).expect("shortlist: rows");
        self.replace_row(r, t);
        r
    }

    fn push_row(&mut self, t: u32) -> usize {
        let r = self.ids.len();
        self.ids.push(t);
        self.stamp.push(0);
        self.dirty.push(false);
        self.slot[t as usize] = r as u32;
        self.mark_dirty(r);
        r
    }

    fn replace_row(&mut self, r: usize, t: u32) {
        self.slot[self.ids[r] as usize] = NONE;
        self.ids[r] = t;
        self.slot[t as usize] = r as u32;
        self.mark_dirty(r);
    }

    fn mark_dirty(&mut self, r: usize) {
        if !self.dirty[r] {
            self.dirty[r] = true;
            self.pending.push(r as u32);
        }
    }

    fn clear_rows(&mut self) {
        for &t in &self.ids {
            self.slot[t as usize] = NONE;
        }
        self.ids.clear();
        self.stamp.clear();
        self.dirty.clear();
        self.pending.clear();
        self.misses = 0;
        self.seen = 0;
        self.active = false;
    }

    /// Every row needs a fresh GPU copy (new GPU buffer).
    fn mark_all_dirty(&mut self) {
        for r in 0..self.ids.len() {
            self.mark_dirty(r);
        }
    }

    /// Hand each stale row once to `f(row, vocabulary ID)` and mark it current.
    fn drain_pending(&mut self, mut f: impl FnMut(u32, u32)) {
        for &r in &self.pending {
            self.dirty[r as usize] = false;
            f(r, self.ids[r as usize]);
        }
        self.pending.clear();
    }
}

/// Push constants of `draft_gather_rows.comp`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GatherPush {
    src: [u64; 3],
    dst: [u64; 3],
    list: u64,
    rb: [u32; 3],
    n: u32,
}

/// Compact head for the next draft step.
#[derive(Clone, Copy)]
pub struct DraftRows {
    /// `rows` rows of the drafting head; logits row r belongs to vocabulary ID `DraftHead::token(r)`
    pub head: GpuMat,
    pub rows: u32,
    /// row refresh to dispatch (GATHER_SHADER, `gather_groups` x 1 x 1, then a barrier) before `head` is read
    pub gather: Option<GatherPush>,
    pub gather_groups: u32,
}

struct GpuRows {
    buf: VkBuffer,
    cap: usize,
    /// plane offsets (q, s, h) and the (dst row, src row) list offset in `buf`
    off: [usize; 3],
    list_off: usize,
}

/// Shortlist plus the compact GPU copy of the drafting head's rows.
pub struct DraftHead {
    list: Shortlist,
    /// drafting head (target LM head or its drafter-only copy); rows are vocabulary IDs
    src: GpuMat,
    /// bytes per row in planes q, s, h (0 = absent)
    rb: [u32; 3],
    /// why this head cannot be shortlisted
    unsupported: Option<&'static str>,
    gpu: Option<GpuRows>,
}

impl DraftHead {
    /// `src` is the head the drafts read; only its first `n_vocab` rows are ever copied.
    pub fn new(src: GpuMat, n_vocab: usize) -> Self {
        let (_, q, s, h) = mat_plane_sizes(src.ty, src.k, 1, "draft head");
        let rb = [q as u32, s as u32, h as u32];
        let unsupported = if src.streamed || src.raw_layout || src.exp_scale != 0 {
            Some("streamed, raw-layout or per-expert-scaled head")
        } else if rb.iter().any(|&b| b & 1 != 0) || n_vocab > src.m as usize {
            Some("unexpected head layout")
        } else {
            None
        };
        Self { list: Shortlist::new(n_vocab), src, rb, unsupported, gpu: None }
    }

    /// See [`Shortlist::set`]. Turning it off frees the compact head.
    pub fn set(&mut self, limit: usize, prompt: &[i32]) {
        let limit = match self.unsupported {
            Some(why) if limit > 0 => {
                eprintln!("draft vocab: shortlist disabled ({why})");
                0
            }
            _ => limit,
        };
        self.list.set(limit, prompt);
        if self.list.limit() == 0 {
            self.gpu = None;
        }
    }

    /// See [`Shortlist::observe`].
    pub fn observe(&mut self, tokens: &[i32]) {
        self.list.observe(tokens);
    }

    /// See [`Shortlist::seed`].
    pub fn seed(&mut self, tokens: &[i32]) {
        if self.unsupported.is_none() {
            self.list.seed(tokens);
        }
    }

    #[inline]
    pub fn token(&self, row: u32) -> u32 {
        self.list.token(row)
    }

    /// One-line state for logs: off, or rows / limit, drafting or full-head fallback, recent misses.
    pub fn status(&self) -> String {
        let l = &self.list;
        if l.limit == 0 {
            return "off".into();
        }
        format!(
            "{}/{} rows, {}, {} misses in last {}",
            l.rows(),
            l.limit,
            if l.active { "shortlist" } else { "full head" },
            l.misses.count_ones(),
            l.seen
        )
    }

    /// Compact head for the next draft, or None to draft with the full head. Call with the GPU idle (the row
    /// list is rewritten in place); the returned gather must run before the head in the same submission.
    pub fn prepare(&mut self, vk: &Arc<VkContext>) -> Option<DraftRows> {
        if !self.list.active() {
            return None;
        }
        let cap = self.list.limit();
        if self.gpu.as_ref().is_none_or(|g| g.cap != cap) {
            self.gpu = None;
            let mut off = [0usize; 3];
            let mut total = 0usize;
            for (o, &b) in off.iter_mut().zip(&self.rb) {
                *o = total;
                total += align256(cap * b as usize);
            }
            let list_off = total;
            total += align256(cap * 8);
            let buf = vk.alloc(total, "draft vocab rows", false);
            self.gpu = Some(GpuRows { buf, cap, off, list_off });
            self.list.mark_all_dirty();
        }
        let g = self.gpu.as_ref().unwrap();
        let plane = |i: usize| if self.rb[i] == 0 { 0 } else { g.buf.addr + g.off[i] as u64 };
        let dst = [plane(0), plane(1), plane(2)];
        // SAFETY: mapped buffer with `cap` (dst, src) pairs at list_off; the GPU is idle (caller contract) and
        // the pending rows are distinct rows below `cap`
        let pairs = unsafe { std::slice::from_raw_parts_mut(g.buf.host.add(g.list_off) as *mut [u32; 2], cap) };
        let mut n = 0usize;
        self.list.drain_pending(|r, t| {
            pairs[n] = [r, t];
            n += 1;
        });
        let rows = self.list.rows();
        let gather = (n > 0).then(|| GatherPush {
            src: [self.src.q, self.src.s, self.src.h],
            dst,
            list: g.buf.addr + g.list_off as u64,
            rb: self.rb,
            n: n as u32,
        });
        let es = |i: usize| (rows * self.rb[i] as usize) as u64;
        let head = GpuMat { q: dst[0], s: dst[1], h: dst[2], m: rows as u32, es_q: es(0), es_s: es(1), es_h: es(2), ..self.src };
        Some(DraftRows { head, rows: rows as u32, gather, gather_groups: (n as u32).min(MAX_GATHER_GROUPS) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(s: &mut Shortlist, toks: impl IntoIterator<Item = i32>) {
        let v: Vec<i32> = toks.into_iter().collect();
        s.observe(&v);
    }

    fn check_maps(s: &Shortlist) {
        assert!(s.rows() <= s.limit());
        for r in 0..s.rows() as u32 {
            assert_eq!(s.slot[s.token(r) as usize], r);
        }
        assert_eq!(s.slot.iter().filter(|&&r| r != NONE).count(), s.rows());
    }

    #[test]
    fn off_limits_allocate_nothing_and_ignore_observations() {
        let mut s = Shortlist::new(1000);
        s.set(0, &[1, 2, 3]);
        feed(&mut s, 0..500);
        assert!(!s.active() && s.rows() == 0 && s.slot.is_empty() && s.count.is_empty());
        s.set(1000, &[1, 2, 3]);
        assert_eq!(s.limit(), 0);
        s.set(5, &[1]);
        assert_eq!(s.limit(), MIN_ROWS);
    }

    #[test]
    fn short_prompt_waits_on_full_head_until_coverage_is_clean() {
        let mut s = Shortlist::new(50_000);
        s.set(1024, &[7, 8, 9]);
        assert!(!s.active(), "no evidence yet");
        // novel output tokens keep missing: stays on the full head while learning them
        feed(&mut s, 100..200);
        assert!(!s.active());
        assert!(s.rows() >= 103);
        // the learned vocabulary repeats: clean window turns the shortlist on
        feed(&mut s, (0..MIN_SEEN as i32).map(|i| 100 + i % 50));
        assert!(!s.active(), "misses still in the window");
        feed(&mut s, (0..WINDOW as i32).map(|i| 100 + i % 50));
        assert!(s.active());
        check_maps(&s);
    }

    #[test]
    fn misses_fall_back_and_recover_with_hysteresis() {
        let mut s = Shortlist::new(50_000);
        s.set(512, &(0..400).collect::<Vec<_>>());
        feed(&mut s, (0..WINDOW as i32).map(|i| i % 300));
        assert!(s.active());
        feed(&mut s, [1000, 1001, 1002]);
        assert!(s.active(), "three misses stay on");
        feed(&mut s, [1003]);
        assert!(!s.active(), "four misses fall back to the full head");
        // the missed tokens were learned; covered tokens push the misses out of the window
        assert!((1000..1004).all(|t| s.slot[t] != NONE));
        feed(&mut s, (0..WINDOW as i32 - 2).map(|i| i % 300));
        assert!(!s.active(), "two misses left");
        feed(&mut s, [5, 6, 7]);
        assert!(s.active());
        check_maps(&s);
    }

    #[test]
    fn full_shortlist_evicts_least_recently_used_and_tracks_dirty_rows_once() {
        let mut s = Shortlist::new(10_000);
        let prompt: Vec<i32> = (0..MIN_ROWS as i32).collect();
        s.set(MIN_ROWS, &prompt);
        assert_eq!(s.rows(), MIN_ROWS);
        let mut got = Vec::new();
        s.drain_pending(|r, t| got.push((r, t)));
        assert_eq!(got.len(), MIN_ROWS);
        feed(&mut s, (1..MIN_ROWS as i32).rev());
        // token 0 is the only row not used since the prompt
        feed(&mut s, [5000]);
        assert_eq!(s.slot[0], NONE);
        assert_ne!(s.slot[5000], NONE);
        feed(&mut s, [5001, 5002]);
        s.mark_all_dirty();
        let mut got = Vec::new();
        s.drain_pending(|r, t| got.push((r, t)));
        assert_eq!(got.len(), MIN_ROWS, "each stale row listed once");
        assert!(got.iter().all(|&(r, t)| s.token(r) == t));
        assert!([5000, 5001, 5002].iter().all(|&t| got.iter().any(|&(_, g)| g == t)));
        assert!(s.pending.is_empty() && s.dirty.iter().all(|&d| !d));
        check_maps(&s);
    }

    #[test]
    fn rows_are_frequency_ranked_not_lowest_ids() {
        let mut s = Shortlist::new(100_000);
        // frequent high IDs from a seed corpus outrank everything else
        let corpus: Vec<i32> = (0..300).flat_map(|i| std::iter::repeat_n(90_000 + i, 1 + (i as usize % 3))).collect();
        s.seed(&corpus);
        s.seed(&[99_999]);
        s.set(MIN_ROWS, &[42, 43]);
        assert_ne!(s.slot[42], NONE);
        assert_ne!(s.slot[43], NONE);
        assert_eq!(s.slot[99_999], NONE, "one-off ID loses to frequent corpus IDs");
        // the most frequent corpus IDs (count 3) are all in
        assert!((0..300usize).filter(|i| i % 3 == 2).all(|i| s.slot[90_000 + i] != NONE));
        check_maps(&s);
    }

    #[test]
    fn same_limit_reuses_rows_and_only_refreshes_changed_ones() {
        let mut s = Shortlist::new(20_000);
        let p1: Vec<i32> = (0..300).collect();
        s.set(MIN_ROWS, &p1);
        s.drain_pending(|_, _| {});
        feed(&mut s, (0..WINDOW as i32).map(|i| 299 - i % 100));
        // the new prompt shares most IDs: only the new ones need GPU rows
        let p2: Vec<i32> = (0..290).chain(10_000..10_010).collect();
        s.set(MIN_ROWS, &p2);
        let mut n = 0;
        s.drain_pending(|_, t| {
            assert!((10_000..10_010).contains(&t) || t < 290);
            n += 1;
        });
        assert!(n <= 20, "refreshed {n} rows");
        assert!((10_000..10_010).all(|t| s.slot[t] != NONE));
        assert!(s.active(), "window kept across requests with the same limit");
        // a different limit rebuilds and restarts the window
        s.set(2 * MIN_ROWS, &p2);
        assert!(!s.active());
        let mut m = 0;
        s.drain_pending(|_, _| m += 1);
        assert_eq!(m, s.rows());
        check_maps(&s);
    }

    #[test]
    fn prompt_longer_than_limit_keeps_most_recent_ids_and_ignores_bad_ids() {
        let mut s = Shortlist::new(5000);
        let prompt: Vec<i32> = (0..2000).chain([-1, 5000, i32::MAX]).collect();
        s.set(MIN_ROWS, &prompt);
        assert_eq!(s.rows(), MIN_ROWS);
        // the most recent half of the rows come from the prompt tail, the rest from the prior
        assert!((2000 - MIN_ROWS / 2..2000).all(|t| s.slot[t] != NONE));
        assert_eq!(s.slot[1500], NONE);
        feed(&mut s, [-3, 5000, 6000]);
        assert_eq!(s.seen, 0);
        check_maps(&s);
    }
}
