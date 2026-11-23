#include "tokenizer.h"
#include "gguf.h"
#include "unicode.h"
#include "util.h"

#include <algorithm>

// GPT-4o pre-tokenizer as used by llama.cpp for tokenizer.ggml.pre = "inkling2"
static const std::vector<std::string> k_regex = {
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
};

void tokenizer::load(const gguf_file & f) {
    if (f.get_str("tokenizer.ggml.model") != "gpt2") die("tokenizer: only gpt2 BPE supported");
    tokens = f.get_str_arr("tokenizer.ggml.tokens");
    const auto & tt = f.get_int_arr("tokenizer.ggml.token_type");
    types.assign(tt.begin(), tt.end());
    tok2id.reserve(tokens.size() * 2);
    for (size_t i = 0; i < tokens.size(); ++i) tok2id.emplace(tokens[i], (int32_t) i);
    const auto & merges = f.get_str_arr("tokenizer.ggml.merges");
    merge_rank.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) merge_rank.emplace(merges[i], (int32_t) i);
    eos = (int32_t) f.get_int("tokenizer.ggml.eos_token_id", -1);
    for (size_t i = 0; i < tokens.size(); ++i)
        if (is_special((int32_t) i) && !tokens[i].empty()) specials.push_back((int32_t) i);
    std::sort(specials.begin(), specials.end(), [&](int32_t a, int32_t b) { return tokens[a].size() > tokens[b].size(); });
}

int32_t tokenizer::find(const std::string & piece) const {
    auto it = tok2id.find(piece);
    return it == tok2id.end() ? -1 : it->second;
}

void tokenizer::bpe(const std::string & word, std::vector<int32_t> & out) const {
    // ignore_merges: a pre-token that is itself a vocabulary entry is emitted directly
    if (int32_t id = find(word); id >= 0) { out.push_back(id); return; }
    std::vector<std::string> sym;
    for (size_t off = 0; off < word.size();) {
        size_t n = std::min(word.size() - off, unicode_len_utf8(word[off]));
        sym.push_back(word.substr(off, n));
        off += n;
    }
    std::string key;
    while (sym.size() > 1) {
        int32_t best = INT32_MAX;
        size_t bi = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            key.assign(sym[i]).append(" ").append(sym[i + 1]);
            auto it = merge_rank.find(key);
            if (it != merge_rank.end() && it->second < best) { best = it->second; bi = i; }
        }
        if (best == INT32_MAX) break;
        sym[bi] += sym[bi + 1];
        sym.erase(sym.begin() + bi + 1);
    }
    for (const auto & s : sym) {
        if (int32_t id = find(s); id >= 0) { out.push_back(id); continue; }
        for (char c : s) {  // byte fallback
            int32_t id = find(unicode_byte_to_utf8((uint8_t) c));
            if (id >= 0) out.push_back(id);
        }
    }
}

std::vector<int32_t> tokenizer::encode(const std::string & text, bool parse_special) const {
    std::vector<int32_t> out;
    auto encode_plain = [&](const std::string & s) {
        if (s.empty()) return;
        for (const auto & w : unicode_regex_split(s, k_regex)) bpe(w, out);
    };
    if (!parse_special) { encode_plain(text); return out; }
    size_t pos = 0, start = 0;
    while (pos < text.size()) {
        int32_t hit = -1;
        if (text[pos] == '<') {
            for (int32_t id : specials) {
                const auto & t = tokens[id];
                if (text.compare(pos, t.size(), t) == 0) { hit = id; break; }
            }
        }
        if (hit >= 0) {
            encode_plain(text.substr(start, pos - start));
            out.push_back(hit);
            pos += tokens[hit].size();
            start = pos;
        } else {
            ++pos;
        }
    }
    encode_plain(text.substr(start));
    return out;
}

std::string tokenizer::decode(int32_t id) const {
    if (id < 0 || id >= (int32_t) tokens.size()) return "";
    const auto & t = tokens[id];
    if (is_special(id)) return t;
    std::string out;
    for (uint32_t cpt : unicode_cpts_from_utf8(t)) out.push_back((char) unicode_cpt_to_byte(cpt));
    return out;
}
