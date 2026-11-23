// Minimal mmap-backed GGUF reader: metadata + tensor directory, zero-copy tensor data.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>
#include <variant>

enum ggml_type_id : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21,
    T_IQ2_S = 22, T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30, T_TQ1_0 = 34, T_TQ2_0 = 35, T_NVFP4 = 40, T_Q2_0 = 42,
};

struct qtype_info { uint32_t block_elems; uint32_t block_bytes; const char * name; };
const qtype_info & qtype(uint32_t t);           // aborts on unknown type
size_t row_bytes(uint32_t t, int64_t ne0);

struct gguf_tensor {
    std::string name;
    uint32_t type;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims;
    uint64_t offset;        // relative to data section
    const uint8_t * data;   // mmap pointer
    size_t nbytes;
    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

using gguf_value = std::variant<int64_t, double, bool, std::string,
                                std::vector<int64_t>, std::vector<double>, std::vector<std::string>, std::vector<bool>>;

class gguf_file {
public:
    explicit gguf_file(const std::string & path);
    ~gguf_file();
    gguf_file(const gguf_file &) = delete;
    gguf_file & operator=(const gguf_file &) = delete;

    bool has(const std::string & k) const { return kv.count(k) != 0; }
    int64_t get_int(const std::string & k) const;
    int64_t get_int(const std::string & k, int64_t def) const;
    double get_float(const std::string & k) const;
    double get_float(const std::string & k, double def) const;
    bool get_bool(const std::string & k, bool def) const;
    const std::string & get_str(const std::string & k) const;
    const std::vector<int64_t> & get_int_arr(const std::string & k) const;
    const std::vector<std::string> & get_str_arr(const std::string & k) const;
    const std::vector<bool> & get_bool_arr(const std::string & k) const;

    const gguf_tensor * find(const std::string & name) const;   // nullptr if absent
    const gguf_tensor & tensor(const std::string & name) const; // aborts if absent

    std::vector<gguf_tensor> tensors;
    std::unordered_map<std::string, gguf_value> kv;
    std::string path;
    int fd = -1;
    uint8_t * map = nullptr;
    size_t map_size = 0;
    size_t data_offset = 0;
private:
    std::unordered_map<std::string, size_t> index;
};
