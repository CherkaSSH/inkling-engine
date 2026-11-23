// Byte-level BPE tokenizer for the GGUF "gpt2" model with the GPT-4o pre-tokenizer (inkling2).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class gguf_file;

class tokenizer {
public:
    void load(const gguf_file & f);
    // parse_special: recognise control tokens (e.g. <|message_user|>) inside the text
    std::vector<int32_t> encode(const std::string & text, bool parse_special) const;
    std::string decode(int32_t id) const;   // raw bytes of one token (special tokens as their text)
    int32_t find(const std::string & piece) const;
    bool is_special(int32_t id) const { return id >= 0 && id < (int32_t) types.size() && (types[id] == 3 || types[id] == 4); }
    size_t size() const { return tokens.size(); }
    int32_t eos = -1;

private:
    void bpe(const std::string & word, std::vector<int32_t> & out) const;
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::unordered_map<std::string, int32_t> tok2id;
    std::unordered_map<std::string, int32_t> merge_rank;   // "left right" -> rank
    std::vector<int32_t> specials;                         // sorted by length, longest first
};
