//! Training-free CPU draft proposer: finds the most recent earlier occurrence of the current context suffix
//! (prompt + generated tokens) and proposes the tokens that followed it. No GPU weights are read for drafting,
//! so a miss costs nothing and a hit is verified in one batched forward call.

use std::collections::HashMap;

/// Suffix match lengths, longest first. Shorter matches are noisier and draft fewer tokens.
const MATCH_LENS: [usize; 3] = [6, 4, 3];
/// Token ids fit in 20 bits (vocab 201024 < 2^20): up to 6 ids plus the length pack into a u128 key.
const ID_BITS: u32 = 20;

pub struct SuffixProposer {
    hist: Vec<i32>,
    /// (match length, packed n-gram) -> index of the token that followed its latest occurrence
    next: HashMap<u128, usize>,
    /// adaptive draft cap: grows after fully accepted drafts, shrinks to the accepted length after a miss
    cap: usize,
    max_draft: usize,
    lengths: &'static [usize],
}

fn key(gram: &[i32]) -> u128 {
    let mut k = gram.len() as u128;
    for &t in gram {
        k = (k << ID_BITS) | (t as u32 & ((1 << ID_BITS) - 1)) as u128;
    }
    k
}

impl SuffixProposer {
    pub fn new(max_draft: usize) -> Self {
        Self { hist: Vec::new(), next: HashMap::new(), cap: max_draft, max_draft, lengths: &MATCH_LENS }
    }

    pub(crate) fn qwen(max_draft: usize, neural: bool) -> Self {
        Self { lengths: if neural { &[5] } else { &[5, 4, 3] }, ..Self::new(max_draft) }
    }

    /// Forget everything and index `ctx` (the prompt).
    pub fn reset(&mut self, ctx: &[i32]) {
        self.hist.clear();
        self.next.clear();
        self.cap = self.max_draft;
        self.extend(ctx);
    }

    pub fn push(&mut self, tok: i32) {
        let l = self.hist.len();
        for &n in self.lengths {
            if l >= n {
                self.next.insert(key(&self.hist[l - n..l]), l);
            }
        }
        self.hist.push(tok);
    }

    pub fn extend(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push(t);
        }
    }

    /// Up to `limit` tokens predicted to follow the current history (empty = no confident match).
    pub fn propose(&self, limit: usize, out: &mut Vec<i32>) {
        self.propose_match(limit, out, self.lengths);
    }

    /// Require the longest match before replacing an available neural draft.
    pub fn propose_copy(&self, limit: usize, out: &mut Vec<i32>) {
        self.propose_match(limit, out, &MATCH_LENS[..1]);
    }

    fn propose_match(&self, limit: usize, out: &mut Vec<i32>, lengths: &[usize]) {
        out.clear();
        let l = self.hist.len();
        for (i, &n) in lengths.iter().enumerate() {
            if l < n {
                continue;
            }
            if let Some(&p) = self.next.get(&key(&self.hist[l - n..l])) {
                // the longest match drafts up to the adaptive cap; each shorter one drafts one token less
                let k = self.cap.saturating_sub(i).max(1).min(limit);
                let period = l - p;
                out.extend_from_slice(&self.hist[p..p + k.min(period)]);
                // Overlapping matches can continue past the history, e.g. repeated indentation.
                if period <= n {
                    for j in period..k {
                        out.push(out[j - period]);
                    }
                }
                return;
            }
        }
    }

    /// Feed back a verify result: `n_acc` of `n_draft` drafted tokens were accepted.
    pub fn record(&mut self, n_draft: usize, n_acc: usize) {
        self.cap = if n_acc == n_draft { (self.cap + 1).min(self.max_draft) } else { (n_acc + 1).min(self.max_draft) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_continuation_of_latest_occurrence() {
        let mut s = SuffixProposer::new(4);
        // "1 2 3 4 5 6 7" then "9 1 2 3 4" -> the 4-gram [1 2 3 4] was followed by 5 6 7; a 4-gram match drafts
        // one token less than the cap of 4
        s.reset(&[1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4]);
        let mut out = Vec::new();
        s.propose(8, &mut out);
        assert_eq!(out, vec![5, 6, 7]);
        // a later occurrence wins over an earlier one
        s.extend(&[8, 8, 1, 2, 3, 4]);
        s.propose(8, &mut out);
        assert_eq!(out, vec![8, 8, 1]);
    }

    #[test]
    fn hybrid_lookup_requires_six_and_continues_periods_within_budget() {
        let mut s = SuffixProposer::new(7);
        let mut out = Vec::new();
        s.reset(&[1, 2, 1, 2, 1, 2, 1]);
        s.propose_copy(7, &mut out);
        assert!(out.is_empty());
        s.push(2);
        s.propose_copy(5, &mut out);
        assert_eq!(out, [1, 2, 1, 2, 1]);
        s.record(5, 0);
        s.propose_copy(7, &mut out);
        assert_eq!(out, [1]);
        s.reset(&[9; 7]);
        s.propose_copy(7, &mut out);
        assert_eq!(out, [9; 7]);
        s.propose_copy(0, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn qwen_uses_shorter_matches_only_without_a_neural_draft() {
        let mut out = Vec::new();
        for neural in [true, false] {
            let mut s = SuffixProposer::qwen(5, neural);
            s.reset(&[1, 2, 1, 2, 1]);
            s.propose(5, &mut out);
            assert_eq!(out.is_empty(), neural);
            s.extend(&[2, 1]);
            s.propose(5, &mut out);
            assert_eq!(out, [2, 1, 2, 1, 2]);
        }
    }

    #[test]
    fn no_match_proposes_nothing() {
        let mut s = SuffixProposer::new(4);
        s.reset(&[1, 2, 3, 4, 5, 6]);
        let mut out = vec![42];
        s.propose(4, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn cap_adapts_to_acceptance() {
        let mut s = SuffixProposer::new(4);
        s.reset(&[1, 2, 3, 10, 11, 12, 13, 14, 1, 2, 3]);
        s.record(4, 1);
        let mut out = Vec::new();
        s.propose(8, &mut out);
        assert_eq!(out, vec![10]); // 3-gram match drafts cap(2) - 2 shorter steps, at least 1
        s.record(1, 1);
        s.record(3, 3);
        s.record(4, 4);
        s.propose(8, &mut out);
        assert_eq!(out, vec![10, 11]); // cap 4, 3-gram is the third match length
    }
}
