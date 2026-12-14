// Byte-level BPE tokenizer for the GGUF "gpt2" model with the GPT-4o pre-tokenizer (inkling2).
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::die;
use crate::gguf::GgufFile;
use crate::unicode::{self, PreTokenizer};

struct Symbol {
    start: usize,
    prev: usize,
    next: usize,
}

#[derive(Default)]
struct BpeScratch {
    symbols: Vec<Symbol>,
    // Rank, left, right, end. The left index breaks equal ranks left-to-right.
    pairs: BinaryHeap<Reverse<(i32, usize, usize, usize)>>,
    key: String,
}

impl BpeScratch {
    fn queue(&mut self, word: &str, left: usize, ranks: &HashMap<String, i32>) {
        let right = self.symbols[left].next;
        let end = self.symbols[right].next;
        let mid = self.symbols[right].start;
        self.key.clear();
        self.key.push_str(&word[self.symbols[left].start..mid]);
        self.key.push(' ');
        self.key.push_str(&word[mid..self.symbols[end].start]);
        if let Some(&rank) = ranks.get(self.key.as_str()) {
            self.pairs.push(Reverse((rank, left, right, end)));
        }
    }

    fn merge(&mut self, word: &str, ranks: &HashMap<String, i32>) {
        self.symbols.clear();
        for (i, (start, _)) in word.char_indices().enumerate() {
            self.symbols.push(Symbol { start, prev: i.saturating_sub(1), next: i + 1 });
        }
        let n = self.symbols.len();
        self.symbols.push(Symbol { start: word.len(), prev: n.saturating_sub(1), next: n });
        for left in 0..n.saturating_sub(1) {
            self.queue(word, left, ranks);
        }
        while let Some(Reverse((_, left, right, end))) = self.pairs.pop() {
            // A previous merge may have removed or enlarged either symbol.
            if self.symbols[left].next != right || self.symbols[right].next != end {
                continue;
            }
            self.symbols[right].next = 0;
            self.symbols[left].next = end;
            self.symbols[end].prev = left;
            if left > 0 {
                self.queue(word, self.symbols[left].prev, ranks);
            }
            if end < n {
                self.queue(word, left, ranks);
            }
        }
    }
}

pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<i32>,
    tok2id: HashMap<String, i32>,
    merge_rank: HashMap<String, i32>,
    specials: Vec<i32>, // sorted by length descending
    pre: PreTokenizer,
    /// inkling2: a pre-token that is itself a vocabulary entry skips the merges (llama.cpp ignore_merges)
    ignore_merges: bool,
    pub eos: i32,
}

impl Tokenizer {
    pub fn load(f: &GgufFile) -> Self {
        if f.get_str("tokenizer.ggml.model") != "gpt2" {
            die!("tokenizer: only gpt2 BPE supported");
        }
        let tokens = f.get_str_arr("tokenizer.ggml.tokens").to_vec();
        let types: Vec<i32> = f
            .get_int_arr("tokenizer.ggml.token_type")
            .iter()
            .map(|&v| v as i32)
            .collect();
        let mut tok2id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            tok2id.insert(t.clone(), i as i32);
        }
        let merges = f.get_str_arr("tokenizer.ggml.merges");
        let mut merge_rank = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            merge_rank.insert(m.clone(), i as i32);
        }
        let eos = f.get_int_or("tokenizer.ggml.eos_token_id", -1) as i32;
        let mut specials: Vec<i32> = (0..tokens.len())
            .filter(|&i| {
                let ty = types.get(i).copied().unwrap_or(0);
                (ty == 3 || ty == 4) && !tokens[i].is_empty()
            })
            .map(|i| i as i32)
            .collect();
        specials.sort_by(|&a, &b| tokens[b as usize].len().cmp(&tokens[a as usize].len()));

        let (pre, ignore_merges) = match f.get_str("tokenizer.ggml.pre") {
            "qwen35" => (PreTokenizer::Qwen35, false),
            "qwen4" => (PreTokenizer::Qwen35, true),
            _ => (PreTokenizer::Gpt4o, true),
        };
        Self {
            tokens,
            types,
            tok2id,
            merge_rank,
            specials,
            pre,
            ignore_merges,
            eos,
        }
    }

    #[inline]
    pub fn is_special(&self, id: i32) -> bool {
        if id < 0 {
            return false;
        }
        matches!(self.types.get(id as usize).copied(), Some(3 | 4))
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn find(&self, piece: &str) -> i32 {
        self.tok2id.get(piece).copied().unwrap_or(-1)
    }

    fn bpe(&self, word: &str, out: &mut Vec<i32>, scratch: &mut BpeScratch) {
        if self.ignore_merges {
            let id = self.find(word);
            if id >= 0 {
                out.push(id);
                return;
            }
        }
        scratch.merge(word, &self.merge_rank);
        let mut i = 0;
        while i + 1 < scratch.symbols.len() {
            let start = scratch.symbols[i].start;
            i = scratch.symbols[i].next;
            let s = &word[start..scratch.symbols[i].start];
            let id = self.find(s);
            if id >= 0 {
                out.push(id);
                continue;
            }
            for b in s.bytes() {
                let bid = self.find(unicode::byte_to_utf8(b));
                if bid >= 0 {
                    out.push(bid);
                }
            }
        }
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        let mut word = String::new();
        let mut scratch = BpeScratch::default();
        // Reuse token ranges already emitted for repeated pieces of this prompt.
        // Keys borrow input text, and no cache survives the request.
        let mut seen = HashMap::new();
        let mut encode_plain = |s, out: &mut Vec<i32>| {
            unicode::for_each_piece(s, self.pre, |piece| {
                if let Some(&(start, end)) = seen.get(piece) {
                    out.extend_from_within(start..end);
                    return;
                }
                let start = out.len();
                unicode::byte_encode(piece, &mut word);
                self.bpe(&word, out, &mut scratch);
                if text.len() >= 1024 && seen.len() < 4096 {
                    seen.insert(piece, (start, out.len()));
                }
            });
        };
        if !parse_special {
            encode_plain(text, &mut out);
            return out;
        }
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut start = 0usize;
        while pos < bytes.len() {
            let mut hit = -1i32;
            if bytes[pos] == b'<' {
                let tail = &text[pos..];
                for &id in &self.specials {
                    let t = &self.tokens[id as usize];
                    if tail.starts_with(t.as_str()) {
                        hit = id;
                        break;
                    }
                }
            }
            if hit >= 0 {
                encode_plain(&text[start..pos], &mut out);
                out.push(hit);
                pos += self.tokens[hit as usize].len();
                start = pos;
            } else {
                pos += 1;
            }
        }
        encode_plain(&text[start..], &mut out);
        out
    }

    #[cfg(test)]
    pub(crate) fn byte_vocab() -> Self {
        let tokens: Vec<_> = (0..=255).map(|b| unicode::byte_to_utf8(b).to_owned()).collect();
        Self {
            tok2id: tokens.iter().cloned().zip(0..).collect(),
            tokens,
            types: Vec::new(),
            merge_rank: HashMap::new(),
            specials: Vec::new(),
            pre: PreTokenizer::Qwen35,
            ignore_merges: false,
            eos: -1,
        }
    }

    /// Raw bytes of one token (special tokens returned as their UTF-8 text).
    pub fn decode_bytes(&self, id: i32) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.tokens.len() {
            return Vec::new();
        }
        let t = &self.tokens[id as usize];
        if self.is_special(id) {
            return t.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(t.len());
        for ch in t.chars() {
            if let Some(b) = unicode::cpt_to_byte(ch as u32) {
                out.push(b);
            }
        }
        out
    }

    /// Lossy UTF-8 string of one token (for display / non-byte-streaming uses).
    pub fn decode(&self, id: i32) -> String {
        String::from_utf8_lossy(&self.decode_bytes(id)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_merges_keep_leftmost_rank_and_refresh_both_neighbors() {
        let tokens: Vec<_> = ["a", "aa", "aaa", "b", "c", "bc", "aabc", "Ġ", "Ġaabc", "<end>"]
            .into_iter().map(str::to_owned).collect();
        let tok = Tokenizer {
            tok2id: tokens.iter().cloned().zip(0..).collect(),
            tokens,
            types: vec![],
            merge_rank: ["a a", "aa a", "b c", "aa bc", "Ġ aabc"]
                .into_iter().map(str::to_owned).zip(0..).collect(),
            specials: vec![9],
            pre: PreTokenizer::Qwen35,
            ignore_merges: false,
            eos: 9,
        };
        assert_eq!(tok.encode("aaaaa", false), [1, 2]);
        assert_eq!(tok.encode(" aabc<end> aabc", true), [8, 9, 8]);
        assert_eq!(tok.encode(&" aabc<end>".repeat(128), true), [8, 9].repeat(128));
    }
}
