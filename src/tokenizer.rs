// Byte-level BPE tokenizer for GGUF "gpt2" vocabularies.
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
    pairs: BinaryHeap<Reverse<(i64, usize, usize, usize)>>,
    key: String,
}

impl BpeScratch {
    fn queue(&mut self, word: &str, left: usize, tok: &Tokenizer) {
        let right = self.symbols[left].next;
        let end = self.symbols[right].next;
        let start = self.symbols[left].start;
        let stop = self.symbols[end].start;
        let mid = self.symbols[right].start;
        let rank = if tok.pre == PreTokenizer::Glimmer {
            // Glimmer lists every valid split, ordered by joined ID then left ID.
            // Use this order directly instead of duplicating 439,802 merge strings.
            tok.ordinary_id(&word[start..stop]).map(|id| {
                (i64::from(id) << 32) | i64::from(tok.find(&word[start..mid]))
            })
        } else if tok.pre == PreTokenizer::TekkenNum3 {
            // Tekken ranks the joined bytes, not the particular split.
            // IDs are the tiktoken ranks plus a constant special-token offset.
            tok.ordinary_id(&word[start..stop]).map(i64::from)
        } else {
            self.key.clear();
            self.key.push_str(&word[start..mid]);
            self.key.push(' ');
            self.key.push_str(&word[mid..stop]);
            tok.merge_rank.get(self.key.as_str()).copied().map(i64::from)
        };
        if let Some(rank) = rank {
            self.pairs.push(Reverse((rank, left, right, end)));
        }
    }

    fn merge(&mut self, word: &str, tok: &Tokenizer) {
        self.symbols.clear();
        for (i, (start, _)) in word.char_indices().enumerate() {
            self.symbols.push(Symbol { start, prev: i.saturating_sub(1), next: i + 1 });
        }
        let n = self.symbols.len();
        self.symbols.push(Symbol { start: word.len(), prev: n.saturating_sub(1), next: n });
        for left in 0..n.saturating_sub(1) {
            self.queue(word, left, tok);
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
                self.queue(word, self.symbols[left].prev, tok);
            }
            if end < n {
                self.queue(word, left, tok);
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
    /// A pre-token that is itself a vocabulary entry skips the merges (llama.cpp ignore_merges).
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
        let (pre, ignore_merges) = match f.get_str("tokenizer.ggml.pre") {
            // The official Glimmer GGUF shares its pre-tokenizer label with Inkling.
            "inkling2" if f.get_str("general.architecture") == "muse-glimmer" => (PreTokenizer::Glimmer, true),
            "qwen35" => (PreTokenizer::Qwen35, false),
            "qwen4" => (PreTokenizer::Qwen35, true),
            "tekken-num3" => (PreTokenizer::TekkenNum3, true),
            _ => (PreTokenizer::Gpt4o, true),
        };
        let mut merge_rank = HashMap::new();
        if !matches!(pre, PreTokenizer::TekkenNum3 | PreTokenizer::Glimmer) {
            let merges = f.get_str_arr("tokenizer.ggml.merges");
            merge_rank.reserve(merges.len());
            for (i, m) in merges.iter().enumerate() {
                merge_rank.insert(m.clone(), i as i32);
            }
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

    fn ordinary_id(&self, piece: &str) -> Option<i32> {
        self.tok2id.get(piece).copied().filter(|&id| {
            !matches!(self.pre, PreTokenizer::TekkenNum3 | PreTokenizer::Glimmer) || !self.is_special(id)
        })
    }

    fn bpe(&self, word: &str, out: &mut Vec<i32>, scratch: &mut BpeScratch) {
        if self.ignore_merges && let Some(id) = self.ordinary_id(word) {
            out.push(id);
            return;
        }
        scratch.merge(word, self);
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
        let max_special = self.specials.first().map_or(0, |&id| self.tokens[id as usize].len());
        let mut pos = 0usize;
        let mut start = 0usize;
        while pos < bytes.len() {
            let mut hit = -1i32;
            if matches!(self.pre, PreTokenizer::TekkenNum3 | PreTokenizer::Glimmer) {
                // All controls in these vocabs end at the first closing bracket.
                // Avoid scanning thousands of specials for each image patch.
                if bytes[pos] == b'<' || (self.pre == PreTokenizer::TekkenNum3 && bytes[pos] == b'[') {
                    let close = if bytes[pos] == b'[' { b']' } else { b'>' };
                    if let Some(n) = bytes[pos..].iter().take(max_special).position(|&b| b == close) {
                        let id = self.find(&text[pos..=pos + n]);
                        if self.is_special(id) {
                            hit = id;
                        }
                    }
                }
            } else if bytes[pos] == b'<' {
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

    #[cfg(test)]
    pub(crate) fn tekken_vocab() -> Self {
        let mut tok = Self::with_markers(PreTokenizer::TekkenNum3, &[
            "[MODEL_SETTINGS]", "[TOOL_CALLS]", "[/THINK]", "[THINK]", "[INST]", "[ARGS]", "</s>", "<s>",
        ]);
        tok.eos = tok.find("</s>");
        tok
    }

    #[cfg(test)]
    pub(crate) fn glimmer_vocab() -> Self {
        let mut tok = Self::with_markers(PreTokenizer::Glimmer, &[
            "<|begin_of_text|>", "<|end_of_text|>", "<|message|>", "<|start|>", "<|patch|>", "<|eom|>", "<|eot|>",
        ]);
        tok.eos = tok.find("<|end_of_text|>");
        tok
    }

    #[cfg(test)]
    fn with_markers(pre: PreTokenizer, markers: &[&str]) -> Self {
        let mut tok = Self::byte_vocab();
        tok.pre = pre;
        tok.ignore_merges = true;
        tok.types.resize(tok.tokens.len(), 1);
        for &marker in markers {
            let id = tok.tokens.len() as i32;
            tok.tokens.push(marker.into());
            tok.tok2id.insert(marker.into(), id);
            tok.specials.push(id);
            tok.types.push(3);
        }
        tok.specials.sort_by_key(|&id| Reverse(tok.tokens[id as usize].len()));
        tok
    }

    /// Raw bytes of one token (special tokens returned as their UTF-8 text).
    pub fn decode_bytes(&self, id: i32) -> Vec<u8> {
        let mut out = Vec::new();
        self.decode_into(id, &mut out);
        out
    }

    pub(crate) fn decode_into(&self, id: i32, out: &mut Vec<u8>) {
        let Some(t) = self.tokens.get(id as usize) else {
            return;
        };
        if self.is_special(id) {
            out.extend_from_slice(t.as_bytes());
            return;
        }
        out.reserve(t.len());
        for ch in t.chars() {
            if let Some(b) = unicode::cpt_to_byte(ch as u32) {
                out.push(b);
            }
        }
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
    fn tekken_ranks_joined_bytes_and_distinguishes_control_tokens() {
        let mut tok = Tokenizer::tekken_vocab();
        for s in ["bc", "ab", "abc", "234", "123", "567"] {
            let id = tok.tokens.len() as i32;
            tok.tokens.push(s.into());
            tok.tok2id.insert(s.into(), id);
            tok.types.push(1);
        }
        let text = "<s>[INST]abcd1234567</s>";
        assert_eq!(tok.encode(text, true), [
            tok.find("<s>"), tok.find("[INST]"), tok.find("abc"), tok.find("d"),
            tok.find("1"), tok.find("234"), tok.find("567"), tok.eos,
        ]);
        assert!(tok.encode(text, false).iter().all(|&id| !tok.is_special(id)));
    }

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
