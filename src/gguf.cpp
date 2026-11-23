#include "gguf.h"
#include "util.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

const qtype_info & qtype(uint32_t t) {
    static const qtype_info F32{1, 4, "f32"}, F16{1, 2, "f16"}, BF16{1, 2, "bf16"},
        Q4_0{32, 18, "q4_0"}, Q4_1{32, 20, "q4_1"}, Q5_0{32, 22, "q5_0"}, Q5_1{32, 24, "q5_1"}, Q8_0{32, 34, "q8_0"},
        Q2_K{256, 84, "q2_K"}, Q3_K{256, 110, "q3_K"}, Q4_K{256, 144, "q4_K"}, Q5_K{256, 176, "q5_K"},
        Q6_K{256, 210, "q6_K"}, IQ2_XXS{256, 66, "iq2_xxs"}, IQ2_XS{256, 74, "iq2_xs"}, IQ3_XXS{256, 98, "iq3_xxs"},
        IQ1_S{256, 50, "iq1_s"}, IQ4_NL{32, 18, "iq4_nl"}, IQ3_S{256, 110, "iq3_s"}, IQ2_S{256, 82, "iq2_s"},
        IQ4_XS{256, 136, "iq4_xs"}, IQ1_M{256, 56, "iq1_m"}, TQ1_0{256, 54, "tq1_0"}, TQ2_0{256, 66, "tq2_0"},
        NVFP4{64, 36, "nvfp4"}, Q2_0{64, 18, "q2_0"};
    switch (t) {
        case T_F32: return F32;      case T_F16: return F16;       case T_BF16: return BF16;
        case T_Q4_0: return Q4_0;    case T_Q4_1: return Q4_1;     case T_Q5_0: return Q5_0;
        case T_Q5_1: return Q5_1;    case T_Q8_0: return Q8_0;     case T_Q2_K: return Q2_K;
        case T_Q3_K: return Q3_K;    case T_Q4_K: return Q4_K;     case T_Q5_K: return Q5_K;
        case T_Q6_K: return Q6_K;    case T_IQ2_XXS: return IQ2_XXS; case T_IQ2_XS: return IQ2_XS;
        case T_IQ3_XXS: return IQ3_XXS; case T_IQ1_S: return IQ1_S; case T_IQ4_NL: return IQ4_NL;
        case T_IQ3_S: return IQ3_S;  case T_IQ2_S: return IQ2_S;   case T_IQ4_XS: return IQ4_XS;
        case T_IQ1_M: return IQ1_M;  case T_TQ1_0: return TQ1_0;   case T_TQ2_0: return TQ2_0;
        case T_NVFP4: return NVFP4;  case T_Q2_0: return Q2_0;
    }
    die("unsupported ggml type %u", t);
}

size_t row_bytes(uint32_t t, int64_t ne0) {
    const auto & q = qtype(t);
    if (ne0 % q.block_elems) die("row of %lld not divisible by %s block", (long long) ne0, q.name);
    return (size_t) (ne0 / q.block_elems) * q.block_bytes;
}

namespace {
struct reader {
    const uint8_t * p, * end;
    template <class T> T get() {
        if (p + sizeof(T) > end) die("gguf: truncated");
        T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (p + n > end) die("gguf: truncated string");
        std::string s((const char *) p, n); p += n; return s;
    }
};

enum { G_U8, G_I8, G_U16, G_I16, G_U32, G_I32, G_F32, G_BOOL, G_STR, G_ARR, G_U64, G_I64, G_F64 };

int64_t read_int(reader & r, uint32_t t) {
    switch (t) {
        case G_U8: return r.get<uint8_t>();   case G_I8: return r.get<int8_t>();
        case G_U16: return r.get<uint16_t>(); case G_I16: return r.get<int16_t>();
        case G_U32: return r.get<uint32_t>(); case G_I32: return r.get<int32_t>();
        case G_U64: return (int64_t) r.get<uint64_t>(); case G_I64: return r.get<int64_t>();
    }
    die("gguf: not an int type %u", t);
}
bool is_int(uint32_t t) { return t <= G_I32 || t == G_U64 || t == G_I64; }

gguf_value read_value(reader & r, uint32_t t) {
    if (is_int(t)) return read_int(r, t);
    if (t == G_F32) return (double) r.get<float>();
    if (t == G_F64) return r.get<double>();
    if (t == G_BOOL) return r.get<uint8_t>() != 0;
    if (t == G_STR) return r.str();
    if (t == G_ARR) {
        uint32_t at = r.get<uint32_t>();
        uint64_t n = r.get<uint64_t>();
        if (is_int(at)) { std::vector<int64_t> v(n); for (auto & x : v) x = read_int(r, at); return v; }
        if (at == G_F32) { std::vector<double> v(n); for (auto & x : v) x = r.get<float>(); return v; }
        if (at == G_F64) { std::vector<double> v(n); for (auto & x : v) x = r.get<double>(); return v; }
        if (at == G_BOOL) { std::vector<bool> v(n); for (size_t i = 0; i < n; ++i) v[i] = r.get<uint8_t>() != 0; return v; }
        if (at == G_STR) { std::vector<std::string> v(n); for (auto & x : v) x = r.str(); return v; }
        die("gguf: unsupported array type %u", at);
    }
    die("gguf: unsupported value type %u", t);
}
} // namespace

gguf_file::gguf_file(const std::string & p) : path(p) {
    fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) die("cannot open %s", p.c_str());
    struct stat st;
    fstat(fd, &st);
    map_size = st.st_size;
    map = (uint8_t *) mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) die("mmap %s failed", p.c_str());

    reader r{map, map + map_size};
    if (r.get<uint32_t>() != 0x46554747) die("%s: not a GGUF file", p.c_str());
    uint32_t version = r.get<uint32_t>();
    if (version < 2) die("gguf v%u unsupported", version);
    uint64_t n_tensors = r.get<uint64_t>();
    uint64_t n_kv = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = r.str();
        uint32_t t = r.get<uint32_t>();
        kv.emplace(std::move(k), read_value(r, t));
    }
    tensors.resize(n_tensors);
    for (auto & t : tensors) {
        t.name = r.str();
        t.n_dims = (int) r.get<uint32_t>();
        for (int d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t) r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
    }
    size_t align = (size_t) get_int("general.alignment", 32);
    data_offset = ((size_t) (r.p - map) + align - 1) / align * align;
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto & t = tensors[i];
        t.nbytes = row_bytes(t.type, t.ne[0]) * (size_t) (t.ne[1] * t.ne[2] * t.ne[3]);
        t.data = map + data_offset + t.offset;
        if (data_offset + t.offset + t.nbytes > map_size) die("tensor %s out of file bounds", t.name.c_str());
        index[t.name] = i;
    }
}

gguf_file::~gguf_file() {
    if (map) munmap(map, map_size);
    if (fd >= 0) close(fd);
}

const gguf_tensor * gguf_file::find(const std::string & name) const {
    auto it = index.find(name);
    return it == index.end() ? nullptr : &tensors[it->second];
}
const gguf_tensor & gguf_file::tensor(const std::string & name) const {
    auto * t = find(name);
    if (!t) die("missing tensor %s", name.c_str());
    return *t;
}

#define GET_KV(k) auto it = kv.find(k); if (it == kv.end())
int64_t gguf_file::get_int(const std::string & k) const {
    GET_KV(k) die("missing key %s", k.c_str());
    if (auto * v = std::get_if<int64_t>(&it->second)) return *v;
    die("key %s is not an int", k.c_str());
}
int64_t gguf_file::get_int(const std::string & k, int64_t def) const { return has(k) ? get_int(k) : def; }
double gguf_file::get_float(const std::string & k) const {
    GET_KV(k) die("missing key %s", k.c_str());
    if (auto * v = std::get_if<double>(&it->second)) return *v;
    if (auto * v = std::get_if<int64_t>(&it->second)) return (double) *v;
    die("key %s is not a float", k.c_str());
}
double gguf_file::get_float(const std::string & k, double def) const { return has(k) ? get_float(k) : def; }
bool gguf_file::get_bool(const std::string & k, bool def) const {
    GET_KV(k) return def;
    if (auto * v = std::get_if<bool>(&it->second)) return *v;
    die("key %s is not a bool", k.c_str());
}
const std::string & gguf_file::get_str(const std::string & k) const {
    GET_KV(k) die("missing key %s", k.c_str());
    if (auto * v = std::get_if<std::string>(&it->second)) return *v;
    die("key %s is not a string", k.c_str());
}
const std::vector<int64_t> & gguf_file::get_int_arr(const std::string & k) const {
    GET_KV(k) die("missing key %s", k.c_str());
    if (auto * v = std::get_if<std::vector<int64_t>>(&it->second)) return *v;
    die("key %s is not an int array", k.c_str());
}
const std::vector<std::string> & gguf_file::get_str_arr(const std::string & k) const {
    GET_KV(k) die("missing key %s", k.c_str());
    if (auto * v = std::get_if<std::vector<std::string>>(&it->second)) return *v;
    die("key %s is not a string array", k.c_str());
}
const std::vector<bool> & gguf_file::get_bool_arr(const std::string & k) const {
    GET_KV(k) die("missing key %s", k.c_str());
    if (auto * v = std::get_if<std::vector<bool>>(&it->second)) return *v;
    die("key %s is not a bool array", k.c_str());
}
