// Byte-level BPE tokenizer for the GGUF "gpt2" model with the GPT-4o pre-tokenizer (inkling2).
use std::collections::HashMap;

use crate::die;
use crate::gguf::GgufFile;
use crate::unicode::{self, PreTokenizer};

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
        let mut tok2id = HashMap::with_capacity(tokens.len() * 2);
        for (i, t) in tokens.iter().enumerate() {
            tok2id.insert(t.clone(), i as i32);
        }
        let merges = f.get_str_arr("tokenizer.ggml.merges");
        let mut merge_rank = HashMap::with_capacity(merges.len() * 2);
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

    fn bpe(&self, word: &str, out: &mut Vec<i32>) {
        if self.ignore_merges {
            let id = self.find(word);
            if id >= 0 {
                out.push(id);
                return;
            }
        }
        let mut sym: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        let mut key = String::with_capacity(64);
        while sym.len() > 1 {
            let mut best = i32::MAX;
            let mut bi = 0usize;
            for i in 0..(sym.len() - 1) {
                key.clear();
                key.push_str(&sym[i]);
                key.push(' ');
                key.push_str(&sym[i + 1]);
                if let Some(&rank) = self.merge_rank.get(key.as_str())
                    && rank < best
                {
                    best = rank;
                    bi = i;
                }
            }
            if best == i32::MAX {
                break;
            }
            let right = sym.remove(bi + 1);
            sym[bi].push_str(&right);
        }
        for s in &sym {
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
        let encode_plain = |s: &str, out: &mut Vec<i32>| {
            if s.is_empty() {
                return;
            }
            for w in unicode::split_and_byte_encode(s, self.pre) {
                self.bpe(&w, out);
            }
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
