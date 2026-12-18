// GPT-2 byte mapping and GGUF BPE pre-tokenizers.
use std::sync::LazyLock;

use fancy_regex::Regex;

const GPT4O_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

static GPT4O_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(GPT4O_PATTERN).expect("invalid GPT-4o pre-tokenizer regex"));

// Muse Glimmer tokenizer.json. Case transitions use Unicode categories, including
// scripts where the Latin-only tests in GPT4O_PATTERN would join different words.
const GLIMMER_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

static GLIMMER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(GLIMMER_PATTERN).expect("invalid Glimmer pre-tokenizer regex"));

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 (Qwen3.5 / Qwen3.8 tokenizer.json)
const QWEN35_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

static QWEN35_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(QWEN35_PATTERN).expect("invalid Qwen3.5 pre-tokenizer regex"));

// NemoChonk tekken.json, v15. Match an entire number here and group it from
// the right below: the original lookahead rescans the suffix for every triple.
const TEKKEN_NUM3_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

static TEKKEN_NUM3_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(TEKKEN_NUM3_PATTERN).expect("invalid Tekken pre-tokenizer regex"));

/// Pre-tokenizer regex, from the GGUF `tokenizer.ggml.pre`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    Gpt4o,
    Glimmer,
    Qwen35,
    TekkenNum3,
}

struct ByteMaps {
    byte_to_char: [char; 256],
    byte_to_utf8: [String; 256],
    cpt_to_byte: Vec<i16>,
}

static BYTE_MAPS: LazyLock<ByteMaps> = LazyLock::new(|| {
    let mut byte_to_char = ['\0'; 256];
    let mut mapped = [false; 256];
    for ch in 0x21u32..=0x7E {
        byte_to_char[ch as usize] = char::from_u32(ch).unwrap();
        mapped[ch as usize] = true;
    }
    for ch in 0xA1u32..=0xAC {
        byte_to_char[ch as usize] = char::from_u32(ch).unwrap();
        mapped[ch as usize] = true;
    }
    for ch in 0xAEu32..=0xFF {
        byte_to_char[ch as usize] = char::from_u32(ch).unwrap();
        mapped[ch as usize] = true;
    }
    let mut n = 0u32;
    for ch in 0..256usize {
        if !mapped[ch] {
            byte_to_char[ch] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    let byte_to_utf8: [String; 256] =
        std::array::from_fn(|i| byte_to_char[i].to_string());
    let max_cpt = byte_to_char.iter().map(|&c| c as usize).max().unwrap_or(0);
    let mut cpt_to_byte = vec![-1i16; max_cpt + 1];
    for (b, &c) in byte_to_char.iter().enumerate() {
        cpt_to_byte[c as usize] = b as i16;
    }
    ByteMaps {
        byte_to_char,
        byte_to_utf8,
        cpt_to_byte,
    }
});

#[inline]
pub fn byte_to_utf8(byte: u8) -> &'static str {
    &BYTE_MAPS.byte_to_utf8[byte as usize]
}

#[inline]
pub fn cpt_to_byte(cpt: u32) -> Option<u8> {
    let v = *BYTE_MAPS.cpt_to_byte.get(cpt as usize)?;
    if v >= 0 { Some(v as u8) } else { None }
}

/// Split `text` with the pre-tokenizer regex and byte-encode each piece
/// into GPT-2 byte-level UTF-8 (exact match with llama.cpp's `unicode_regex_split`).
pub fn split_and_byte_encode(text: &str, pre: PreTokenizer) -> Vec<String> {
    let mut out = Vec::new();
    for_each_piece(text, pre, |piece| {
        let mut enc = String::new();
        byte_encode(piece, &mut enc);
        out.push(enc);
    });
    out
}

pub(crate) fn byte_encode(piece: &str, enc: &mut String) {
    let maps = &*BYTE_MAPS;
    enc.clear();
    enc.reserve(piece.len());
    for b in piece.bytes() {
        enc.push(maps.byte_to_char[b as usize]);
    }
}

pub(crate) fn for_each_piece<'a>(text: &'a str, pre: PreTokenizer, mut emit: impl FnMut(&'a str)) {
    let re: &Regex = match pre {
        PreTokenizer::Gpt4o => &GPT4O_RE,
        PreTokenizer::Glimmer => &GLIMMER_RE,
        PreTokenizer::Qwen35 => &QWEN35_RE,
        PreTokenizer::TekkenNum3 => &TEKKEN_NUM3_RE,
    };
    let mut pos = 0;
    while pos < text.len() {
        let Ok(Some(m)) = re.find_from_pos(text, pos) else {
            emit(&text[pos..]);
            break;
        };
        if m.start() > pos {
            emit(&text[pos..m.start()]);
        }
        if m.end() > m.start() {
            let piece = m.as_str();
            let mut start = 0;
            if pre == PreTokenizer::TekkenNum3 && piece.starts_with(char::is_numeric) {
                let digits = piece.chars().count();
                for (i, (byte, _)) in piece.char_indices().enumerate().skip(1) {
                    if (digits - i) % 3 == 0 {
                        emit(&piece[start..byte]);
                        start = byte;
                    }
                }
            }
            emit(&piece[start..]);
            pos = m.end();
        } else {
            let next = pos + text[pos..].chars().next().unwrap().len_utf8();
            emit(&text[pos..next]);
            pos = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_splits_unicode_case_and_keeps_contractions() {
        let mut pieces = Vec::new();
        for_each_piece("I'm ÉlÈve1234567.٠١٢٣Ⅳ!", PreTokenizer::Glimmer, |p| pieces.push(p));
        assert_eq!(pieces, ["I'm", " Él", "Ève", "123", "456", "7", ".", "٠١٢", "٣Ⅳ", "!"]);
    }

    #[test]
    fn tekken_groups_numbers_from_the_right_and_splits_contractions() {
        let mut pieces = Vec::new();
        for_each_piece("I'm ÉlÈve1234567.٠١٢٣Ⅳ!", PreTokenizer::TekkenNum3, |p| pieces.push(p));
        assert_eq!(pieces, ["I", "'m", " Él", "Ève", "1", "234", "567", ".", "٠١", "٢٣Ⅳ", "!"]);
    }
}
