#include "twodsd_drafter.h"
#include "util.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace {

struct mv_push {
    uint64_t Wq, Ws, Wh, Wg, X0, X1, X2, Y, E0, E1, E2, E3;
    uint32_t K, M, b1, b2, xstride, ystride, blk_row, yoff, pos0, chan_off, ring, blockstart;
    float cap;
    uint32_t ntok, ring_stride, nwg;
};

struct xmx_push {
    uint64_t Wq, Ws, Wh, Wg, X, Y;
    uint32_t K, M, blk_row, ntok, xstride, ystride, yoff, r_begin;
};

struct elem_norm_push {
    uint64_t X, ADD, NW, O, OQ;
    uint32_t x_off, pad0;
};

struct elem_swiglu_push {
    uint64_t GU, OQ;
};

struct comb_push {
    uint64_t PART, OUTQ;
    uint32_t nsplit, pad0;
};

struct gather_push {
    uint64_t SRC, DST, IDX;
    uint32_t dim, n, src_stride, src_off, dst_stride, dst_off, pad0, pad1;
};

struct argmax_push {
    uint64_t LOGITS, OUT_IDS;
    uint32_t n_rows, n_vocab;
    float softcap;
    uint32_t pad0;
};

struct fc_quant_push {
    uint64_t X, OQ;
    uint32_t K, n, x_stride, pad0;
};

struct kv_rope_push {
    uint64_t KV, KNORM, KC, VC, POS, DST_ROW;
    uint32_t pos0, dst0, n, pad0;
    float rope_theta, eps;
};

struct qk_rope_var_push {
    uint64_t QKV, QNORM, KNORM, POS;
    uint32_t total_q, pad0;
    float rope_theta, eps;
};

struct drafter_attn_push {
    uint64_t QKV, PK, PV, SK, SV, LEAVES, PART;
    uint32_t prefix_len, nsplit;
    float scale;
    uint32_t pad0;
};

struct markov_p0_push {
    uint64_t W1, W2Q, W2S, BASE, PREV, LEAF_INFO, WG_MAX_V, WG_MAX_I;
    uint32_t n_vocab, slot, pad0, pad1;
};

struct markov_p1_push {
    uint64_t WG_MAX_V, WG_MAX_I, PREV, LEAF_INFO, HID, W1, CONF_W, OUT_TOKS, OUT_CONF, IND_NEXT, HOT_IDS;
    uint32_t slot, max_slots, gate_mode, pad0;
    float conf_b, conf_thresh;
};

struct markov_gate_push {
    uint64_t HID, W1, CONF_W, PREV, LEAF_INFO, OUT_CONF, IND;
    uint32_t n_leaves, max_slots, lm_gx, lm_gy;
    float conf_b, conf_thresh;
};

static constexpr uint32_t MV_WG = 64;
static constexpr uint32_t R_ROWS = 2;
static constexpr uint32_t blob(uint32_t K) { return K + K / 2; }
static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static const char * tname(uint32_t t) {
    switch (t) {
        case T_Q4_K: return "Q4_K"; case T_Q6_K: return "Q6_K"; case T_Q8_0: return "Q8_0";
        case T_Q5_0: return "Q5_0"; case T_Q2_0: return "Q2_0"; case T_IQ1_S: return "IQ1_S";
        case T_NVFP4: return "NVFP4"; case T_BF16: return "BF16"; case T_F16: return "F16";
    }
    die("twodsd_drafter: no kernel for weight type %u", t);
}

static uint32_t unit_of(uint32_t t) {
    switch (t) {
        case T_Q4_K: case T_Q8_0: case T_Q5_0: return 32;
        case T_Q6_K: case T_Q2_0: case T_IQ1_S: case T_NVFP4: case T_BF16: case T_F16: return 16;
    }
    die("twodsd_drafter: no unit size for type %u", t);
}

static uint32_t lpr_for(uint32_t t, uint32_t K) {
    const uint32_t units = K / unit_of(t);
    if (units % 8 == 0 && units >= 48) return 8;
    if (units % 16 == 0) return 16;
    return 4;
}

static std::string mvq_name(uint32_t t, int nt, int epi, uint32_t lpr, uint32_t r) {
    return std::string("mvq_") + tname(t) + "_n" + std::to_string(nt) + "_e" + std::to_string(epi) +
           "_l" + std::to_string(lpr) + "_r" + std::to_string(r);
}

template <class F> static void parallel_rows(int64_t n, F && f) {
    const int nt = (int) std::min<int64_t>(8, std::max<int64_t>(1, n / 64));
    if (nt == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        int64_t a = n * i / nt, b = n * (i + 1) / nt;
        th.emplace_back([&, a, b] { f(a, b); });
    }
    for (auto & t : th) t.join();
}

enum class st_dtype { bf16, f16, f32 };

struct st_tensor {
    std::string name;
    st_dtype dtype = st_dtype::bf16;
    std::vector<int64_t> shape;
    const uint8_t * data = nullptr;
    size_t nbytes = 0;

    int64_t nelements() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    float read_f32(size_t idx) const {
        if (dtype == st_dtype::bf16) return bf16_to_f32(((const uint16_t *) data)[idx]);
        if (dtype == st_dtype::f16) return fp16_to_f32(((const uint16_t *) data)[idx]);
        return ((const float *) data)[idx];
    }
};

struct safetensors_file {
    int fd = -1;
    uint8_t * map = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, st_tensor> tensors;

    explicit safetensors_file(const std::string & path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) die("twodsd_drafter: cannot open %s", path.c_str());
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) die("twodsd_drafter: invalid safetensors %s", path.c_str());
        size = (size_t) st.st_size;
        map = (uint8_t *) mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) die("twodsd_drafter: mmap failed on %s", path.c_str());

        uint64_t hdr_len = 0;
        memcpy(&hdr_len, map, 8);
        if (8 + hdr_len > size) die("twodsd_drafter: corrupt safetensors header in %s", path.c_str());

        auto j = nlohmann::json::parse(map + 8, map + 8 + hdr_len);
        const uint8_t * base = map + 8 + hdr_len;
        const size_t data_size = size - 8 - hdr_len;

        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto & obj = it.value();
            st_tensor t;
            t.name = it.key();
            const std::string dt = obj.at("dtype").get<std::string>();
            if (dt == "BF16") t.dtype = st_dtype::bf16;
            else if (dt == "F16") t.dtype = st_dtype::f16;
            else if (dt == "F32") t.dtype = st_dtype::f32;
            else continue;
            for (const auto & d : obj.at("shape")) t.shape.push_back(d.get<int64_t>());
            const auto & offs = obj.at("data_offsets");
            const size_t a = offs.at(0).get<size_t>();
            const size_t b = offs.at(1).get<size_t>();
            if (b > data_size || a > b) die("twodsd_drafter: out-of-range tensor %s", t.name.c_str());
            t.data = base + a;
            t.nbytes = b - a;
            tensors.emplace(t.name, std::move(t));
        }
    }

    ~safetensors_file() {
        if (map && map != MAP_FAILED) munmap(map, size);
        if (fd >= 0) close(fd);
    }

    bool has(const std::string & name) const { return tensors.count(name) != 0; }
    const st_tensor & get(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) die("twodsd_drafter: missing tensor '%s'", name.c_str());
        return it->second;
    }
};

static uint16_t rd16(const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }

// Parse PyTorch uncompressed ZIP archive (mask_embedding.pt) natively without libtorch.
static bool load_mask_embedding_pt(const std::string & path, int expected_dim, std::vector<float> & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (buf.size() < 22) die("twodsd_drafter: truncated %s", path.c_str());

    // Find End of Central Directory (0x06054b50)
    size_t eocd = std::string::npos;
    const size_t min_pos = buf.size() > 65557 ? buf.size() - 65557 : 0;
    for (size_t i = buf.size() - 22; ; --i) {
        if (rd32(buf.data() + i) == 0x06054b50u) { eocd = i; break; }
        if (i == min_pos) break;
    }
    if (eocd == std::string::npos) die("twodsd_drafter: %s is not a valid ZIP archive", path.c_str());

    const uint16_t n_entries = rd16(buf.data() + eocd + 10);
    const uint32_t cd_off = rd32(buf.data() + eocd + 16);
    std::string pkl_bytes;
    const uint8_t * raw_ptr = nullptr;
    size_t raw_len = 0;

    size_t p = cd_off;
    for (uint16_t e = 0; e < n_entries; ++e) {
        if (p + 46 > buf.size() || rd32(buf.data() + p) != 0x02014b50u)
            die("twodsd_drafter: corrupt ZIP central directory in %s", path.c_str());
        const uint16_t method = rd16(buf.data() + p + 10);
        const uint32_t uncomp = rd32(buf.data() + p + 24);
        const uint16_t name_len = rd16(buf.data() + p + 28);
        const uint16_t extra_len = rd16(buf.data() + p + 30);
        const uint16_t comm_len = rd16(buf.data() + p + 32);
        const uint32_t lh_off = rd32(buf.data() + p + 42);
        std::string name((const char *) buf.data() + p + 46, name_len);
        p += 46 + name_len + extra_len + comm_len;

        if (lh_off + 30 > buf.size() || rd32(buf.data() + lh_off) != 0x04034b50u)
            die("twodsd_drafter: corrupt ZIP local header in %s", path.c_str());
        const uint16_t lh_name = rd16(buf.data() + lh_off + 26);
        const uint16_t lh_extra = rd16(buf.data() + lh_off + 28);
        const size_t data_off = (size_t) lh_off + 30 + lh_name + lh_extra;
        if (data_off + uncomp > buf.size()) die("twodsd_drafter: truncated entry %s in %s", name.c_str(), path.c_str());
        if (method != 0) die("twodsd_drafter: compressed ZIP entry %s not supported", name.c_str());

        if (name.ends_with("/data.pkl") || name == "data.pkl") {
            pkl_bytes.assign((const char *) buf.data() + data_off, uncomp);
        } else if (name.ends_with("/data/0") || name == "data/0") {
            raw_ptr = buf.data() + data_off;
            raw_len = uncomp;
        }
    }
    if (!raw_ptr) die("twodsd_drafter: data/0 not found in %s", path.c_str());

    out.resize(expected_dim);
    if (pkl_bytes.find("BFloat16Storage") != std::string::npos) {
        if (raw_len != (size_t) expected_dim * 2) die("twodsd_drafter: mask_embedding BF16 size mismatch (%zu)", raw_len);
        const uint16_t * s = (const uint16_t *) raw_ptr;
        for (int i = 0; i < expected_dim; ++i) out[i] = bf16_to_f32(s[i]);
    } else if (pkl_bytes.find("HalfStorage") != std::string::npos) {
        if (raw_len != (size_t) expected_dim * 2) die("twodsd_drafter: mask_embedding F16 size mismatch (%zu)", raw_len);
        const uint16_t * s = (const uint16_t *) raw_ptr;
        for (int i = 0; i < expected_dim; ++i) out[i] = fp16_to_f32(s[i]);
    } else if (pkl_bytes.find("FloatStorage") != std::string::npos) {
        if (raw_len != (size_t) expected_dim * 4) die("twodsd_drafter: mask_embedding F32 size mismatch (%zu)", raw_len);
        memcpy(out.data(), raw_ptr, (size_t) expected_dim * 4);
    } else {
        die("twodsd_drafter: unknown storage dtype in %s", path.c_str());
    }
    return true;
}

} // namespace

twodsd_drafter::alloc_t twodsd_drafter::w_alloc(size_t bytes) {
    bytes = align256(bytes);
    if (w_used + bytes > weights_buf.size)
        die("twodsd_drafter: weights buffer overflow (%zu + %zu > %zu)", w_used, bytes, weights_buf.size);
    alloc_t a{weights_buf.addr + w_used, weights_buf.host + w_used};
    w_used += bytes;
    return a;
}

twodsd_drafter::twodsd_drafter(const std::string & dir, model & target, engine & eng, vk_context & vk_, int n_ctx_, bool verbose,
                               int draft_vocab, bool draft_q4)
    : M(target), E(eng), vk(vk_), n_ctx(n_ctx_) {
    const double t0 = now_s();

    // 1. Parse config.json
    const std::string cfg_path = dir + "/config.json";
    std::ifstream cfg_in(cfg_path);
    if (!cfg_in) die("twodsd_drafter: cannot open %s", cfg_path.c_str());
    auto cfg = nlohmann::json::parse(cfg_in);

    n_layer = cfg.at("num_hidden_layers").get<int>();
    n_embd = cfg.at("hidden_size").get<int>();
    n_ff = cfg.at("intermediate_size").get<int>();
    n_head = cfg.at("num_attention_heads").get<int>();
    n_head_kv = cfg.at("num_key_value_heads").get<int>();
    head_dim = cfg.at("head_dim").get<int>();
    rope_theta = cfg.value("rope_theta", 1e6f);
    eps = cfg.value("rms_norm_eps", 1e-6f);
    block_size = cfg.value("block_size", 8);
    n_vocab = target.hp.n_vocab;

    if (n_embd != 2304 || n_ff != 9216 || n_head != 24 || n_head_kv != 8 || head_dim != 128)
        die("twodsd_drafter: unsupported dims (E=%d FF=%d H=%d/%d D=%d)", n_embd, n_ff, n_head, n_head_kv, head_dim);
    if (block_size < 2 || block_size > MAX_BLOCK)
        die("twodsd_drafter: unsupported block_size=%d (max %d)", block_size, MAX_BLOCK);
    if (cfg.value("vocab_size", n_vocab) != n_vocab)
        die("twodsd_drafter: vocab mismatch (%d vs target %d)", cfg.value("vocab_size", n_vocab), n_vocab);

    const auto & lcfg = cfg.at("loopedtf_drafter");
    const std::string fmt = lcfg.value("input_format", "");
    if (fmt != "loop-context")
        die("twodsd_drafter: expected input_format 'loop-context', got '%s'", fmt.c_str());
    target_loops = lcfg.value("target_loops", target.hp.n_passes);
    for (const auto & fl : lcfg.at("feature_layers_per_loop")) feature_layers.push_back(fl.get<int>());
    if (!feature_layers.empty() && feature_layers.back() == target.hp.n_layer) {
        final_feature = true;
        feature_layers.pop_back();
    }
    feat_dim = (int) (feature_layers.size() + (final_feature ? 1 : 0)) * n_embd;

    if (lcfg.contains("dspark") && !lcfg.at("dspark").is_null()) {
        const auto & dcfg = lcfg.at("dspark");
        has_dspark = true;
        const std::string kind = dcfg.value("markov_head_type", "vanilla");
        if (kind != "vanilla")
            die("twodsd_drafter: unsupported dspark markov_head_type '%s' (expected 'vanilla')", kind.c_str());
        markov_rank = dcfg.value("markov_rank", 256);
        if (markov_rank != 256) die("twodsd_drafter: unsupported markov_rank=%d (expected 256)", markov_rank);
        first_slot = dcfg.value("sample_from_anchor", false) ? 0 : 1;
    }

    // 2. Load mask embedding (mask_embedding.pt or fallback to target token embedding)
    const std::string mask_path = dir + "/mask_embedding.pt";
    if (!load_mask_embedding_pt(mask_path, n_embd, mask_embd)) {
        const int mask_id = cfg.at("dflash_config").at("mask_token_id").get<int>();
        mask_embd.resize(n_embd);
        target.embed(mask_id, mask_embd.data());
    }

    // 3. Open model.safetensors and size GPU weights buffer
    safetensors_file sf(dir + "/model.safetensors");
    const auto & t_fc = sf.get("fc.weight");
    if (t_fc.shape.size() != 2 || t_fc.shape[0] != n_embd || t_fc.shape[1] != feat_dim)
        die("twodsd_drafter: unexpected fc.weight shape [%lld, %lld] (expected [%d, %d])",
            t_fc.shape.size() > 0 ? (long long) t_fc.shape[0] : -1LL,
            t_fc.shape.size() > 1 ? (long long) t_fc.shape[1] : -1LL, n_embd, feat_dim);

    auto q8_bytes = [](int64_t rows, int64_t cols) -> size_t {
        const int64_t nb = cols / 32;
        return align256((size_t) rows * nb * 32) + align256((size_t) rows * nb * 2);
    };
    auto q4k_bytes = [](int64_t rows, int64_t cols) -> size_t {
        const int64_t nb = cols / 256;
        return align256((size_t) rows * nb * 144);
    };
    auto bb_bytes = [&](int64_t rows, int64_t cols) -> size_t {
        return (draft_q4 && cols % 256 == 0) ? q4k_bytes(rows, cols) : q8_bytes(rows, cols);
    };

    draft_n_vocab = n_vocab;
    const size_t out_row_q = M.output.M ? (size_t) (M.output.es_q / M.output.M) : 0;
    const size_t out_row_s = M.output.M ? (size_t) (M.output.es_s / M.output.M) : 0;
    const size_t out_row_h = M.output.M ? (size_t) (M.output.es_h / M.output.M) : 0;
    const bool use_hot_vocab = has_dspark && draft_vocab > 0 && draft_vocab < n_vocab &&
                               (out_row_q % 4 == 0) && (out_row_s % 4 == 0) && (out_row_h % 4 == 0);
    if (use_hot_vocab) {
        draft_n_vocab = std::min(n_vocab, std::max(512, (draft_vocab + 255) & ~255));
    }

    size_t w_cap = 0;
    w_cap += bb_bytes(n_embd, feat_dim);                        // fc
    w_cap += align256((size_t) n_embd * 4) * 2;                 // hidden_norm, norm
    for (int l = 0; l < n_layer; ++l) {
        w_cap += align256((size_t) n_embd * 4) * 2;             // input_layernorm, post_attention_layernorm
        w_cap += align256((size_t) head_dim * 4) * 2;           // q_norm, k_norm
        w_cap += bb_bytes(5120, n_embd);                        // qkv (kv aliases rows 3072..5119)
        w_cap += bb_bytes(n_embd, 3072);                        // wo
        w_cap += bb_bytes(18432, n_embd);                       // gate_up
        w_cap += bb_bytes(n_embd, n_ff);                        // down
    }
    if (has_dspark) {
        w_cap += align256((size_t) n_vocab * markov_rank * 2);  // markov_w1 BF16
        w_cap += q8_bytes(draft_n_vocab, markov_rank);          // markov_w2 Q8_0 (full or hot)
        if (use_hot_vocab) {
            w_cap += align256((size_t) draft_n_vocab * 4);              // b_hot_ids
            w_cap += align256((size_t) draft_n_vocab * out_row_q);      // draft_output.q
            if (out_row_s) w_cap += align256((size_t) draft_n_vocab * out_row_s);
            if (out_row_h) w_cap += align256((size_t) draft_n_vocab * out_row_h);
        }
        if (sf.has("confidence_head.proj.weight")) {
            has_confidence = true;
            w_cap += align256((size_t) (n_embd + markov_rank) * 4);
        }
    }
    weights_buf = vk.alloc(w_cap, "2dsd drafter weights");

    auto upload_f32 = [&](const st_tensor & t) -> uint64_t {
        const int64_t ne = t.nelements();
        auto a = w_alloc((size_t) ne * 4);
        float * dst = (float *) a.host;
        for (int64_t i = 0; i < ne; ++i) dst[i] = t.read_f32((size_t) i);
        return a.addr;
    };

    auto upload_q8 = [&](const std::vector<const st_tensor *> & parts) -> gpu_mat {
        const st_tensor & p0 = *parts[0];
        gpu_mat m{};
        m.type = T_Q8_0;
        m.K = (uint32_t) p0.shape[1];
        int64_t M_rows = 0;
        for (auto * p : parts) {
            if (p->shape.size() != 2 || p->shape[1] != p0.shape[1])
                die("twodsd_drafter: mat shape mismatch at %s", p->name.c_str());
            M_rows += p->shape[0];
        }
        m.M = (uint32_t) M_rows;
        m.blk_row = m.K / 32;
        const int64_t nb = m.blk_row;
        m.es_q = (uint64_t) M_rows * nb * 32;
        m.es_s = (uint64_t) M_rows * nb * 2;
        auto aq = w_alloc(m.es_q);
        auto as = w_alloc(m.es_s);
        m.q = aq.addr;
        m.s = as.addr;

        int64_t row0 = 0;
        for (auto * p : parts) {
            const int64_t rows = p->shape[0];
            parallel_rows(rows, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    const int64_t g0 = (row0 + r) * nb;
                    for (int64_t b = 0; b < nb; ++b) {
                        float tmp[32], amax = 0.0f;
                        const size_t base = (size_t) r * m.K + (size_t) b * 32;
                        for (int i = 0; i < 32; ++i) {
                            const float v = p->read_f32(base + i);
                            tmp[i] = v;
                            amax = std::max(amax, std::abs(v));
                        }
                        const float d = amax / 127.0f;
                        const float id = d > 0.0f ? 1.0f / d : 0.0f;
                        const uint16_t dh = f32_to_fp16(d);
                        memcpy(as.host + (g0 + b) * 2, &dh, 2);
                        int8_t * dst = (int8_t *) (aq.host + (g0 + b) * 32);
                        for (int i = 0; i < 32; ++i)
                            dst[i] = (int8_t) std::clamp((int) std::lrintf(tmp[i] * id), -127, 127);
                    }
                }
            });
            row0 += rows;
        }
        return m;
    };

    auto upload_q4k = [&](const std::vector<const st_tensor *> & parts) -> gpu_mat {
        const st_tensor & p0 = *parts[0];
        gpu_mat m{};
        m.type = T_Q4_K;
        m.K = (uint32_t) p0.shape[1];
        int64_t M_rows = 0;
        for (auto * p : parts) {
            if (p->shape.size() != 2 || p->shape[1] != p0.shape[1])
                die("twodsd_drafter: mat shape mismatch at %s", p->name.c_str());
            M_rows += p->shape[0];
        }
        m.M = (uint32_t) M_rows;
        m.blk_row = m.K / 256;
        const int64_t nb = m.blk_row;
        m.es_q = (uint64_t) M_rows * nb * 144;
        auto aq = w_alloc(m.es_q);
        m.q = aq.addr;

        int64_t row0 = 0;
        for (auto * p : parts) {
            const int64_t rows = p->shape[0];
            parallel_rows(rows, [&](int64_t r0, int64_t r1) {
                float x[256];
                for (int64_t r = r0; r < r1; ++r) {
                    const int64_t g0 = (row0 + r) * nb;
                    for (int64_t b = 0; b < nb; ++b) {
                        const size_t base = (size_t) r * m.K + (size_t) b * 256;
                        for (int i = 0; i < 256; ++i) x[i] = p->read_f32(base + i);
                        float scales[8], mins[8], max_scale = 0.0f, max_min = 0.0f;
                        for (int sb = 0; sb < 8; ++sb) {
                            float vmin = 0.0f, vmax = 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                const float v = x[sb * 32 + i];
                                vmin = std::min(vmin, v);
                                vmax = std::max(vmax, v);
                            }
                            scales[sb] = (vmax - vmin) * (1.0f / 15.0f);
                            mins[sb] = -vmin;
                            max_scale = std::max(max_scale, scales[sb]);
                            max_min = std::max(max_min, mins[sb]);
                        }
                        const uint16_t d_h = f32_to_fp16(max_scale * (1.0f / 63.0f));
                        const uint16_t dmin_h = f32_to_fp16(max_min * (1.0f / 63.0f));
                        const float d = fp16_to_f32(d_h);
                        const float dmin = fp16_to_f32(dmin_h);
                        const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
                        const float inv_dm = dmin > 0.0f ? 1.0f / dmin : 0.0f;

                        uint8_t ls[8], lm[8];
                        for (int sb = 0; sb < 8; ++sb) {
                            ls[sb] = (uint8_t) std::clamp((int) std::lrintf(scales[sb] * inv_d), 0, 63);
                            lm[sb] = (uint8_t) std::clamp((int) std::lrintf(mins[sb] * inv_dm), 0, 63);
                        }
                        uint8_t * out = aq.host + (g0 + b) * 144;
                        memcpy(out, &d_h, 2);
                        memcpy(out + 2, &dmin_h, 2);
                        uint8_t * sc = out + 4;
                        for (int j = 0; j < 4; ++j) {
                            sc[j] = (uint8_t) (ls[j] | ((ls[j + 4] >> 4) << 6));
                            sc[j + 4] = (uint8_t) (lm[j] | ((lm[j + 4] >> 4) << 6));
                            sc[j + 8] = (uint8_t) ((ls[j + 4] & 0xF) | ((lm[j + 4] & 0xF) << 4));
                        }
                        uint8_t * qs = out + 16;
                        for (int c = 0; c < 4; ++c) {
                            const float sc0 = d * ls[2 * c], mn0 = dmin * lm[2 * c];
                            const float sc1 = d * ls[2 * c + 1], mn1 = dmin * lm[2 * c + 1];
                            const float is0 = sc0 > 0.0f ? 1.0f / sc0 : 0.0f;
                            const float is1 = sc1 > 0.0f ? 1.0f / sc1 : 0.0f;
                            const float * x0 = x + c * 64;
                            const float * x1 = x0 + 32;
                            uint8_t * q = qs + c * 32;
                            for (int l = 0; l < 32; ++l) {
                                const uint8_t q0 = (uint8_t) std::clamp((int) std::lrintf((x0[l] + mn0) * is0), 0, 15);
                                const uint8_t q1 = (uint8_t) std::clamp((int) std::lrintf((x1[l] + mn1) * is1), 0, 15);
                                q[l] = (uint8_t) (q0 | (q1 << 4));
                            }
                        }
                    }
                }
            });
            row0 += rows;
        }
        return m;
    };

    auto upload_bb = [&](const std::vector<const st_tensor *> & parts) -> gpu_mat {
        return (draft_q4 && parts[0]->shape[1] % 256 == 0) ? upload_q4k(parts) : upload_q8(parts);
    };

    fc = upload_bb({&t_fc});
    b_hidden_norm = upload_f32(sf.get("hidden_norm.weight"));
    b_norm = upload_f32(sf.get("norm.weight"));

    layers.resize(n_layer);
    for (int l = 0; l < n_layer; ++l) {
        auto & L = layers[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string a = p + "self_attn.";
        L.input_norm = upload_f32(sf.get(p + "input_layernorm.weight"));
        L.post_norm = upload_f32(sf.get(p + "post_attention_layernorm.weight"));
        L.q_norm = upload_f32(sf.get(a + "q_norm.weight"));
        L.k_norm = upload_f32(sf.get(a + "k_norm.weight"));
        L.qkv = upload_bb({&sf.get(a + "q_proj.weight"), &sf.get(a + "k_proj.weight"), &sf.get(a + "v_proj.weight")});
        // Alias KV to rows [3072..5119] of QKV — zero duplicate memory
        L.kv = L.qkv;
        L.kv.M = 2048;
        if (L.qkv.type == T_Q4_K) {
            L.kv.q = L.qkv.q + (uint64_t) 3072 * L.qkv.blk_row * 144;
            L.kv.s = 0;
        } else {
            L.kv.q = L.qkv.q + (uint64_t) 3072 * L.qkv.blk_row * 32;
            L.kv.s = L.qkv.s + (uint64_t) 3072 * L.qkv.blk_row * 2;
        }
        L.wo = upload_bb({&sf.get(a + "o_proj.weight")});
        L.gate_up = upload_bb({&sf.get(p + "mlp.gate_proj.weight"), &sf.get(p + "mlp.up_proj.weight")});
        L.down = upload_bb({&sf.get(p + "mlp.down_proj.weight")});
    }

    if (has_dspark) {
        const auto & t_w1 = sf.get("markov_head.markov_w1.weight");
        if (t_w1.shape.size() != 2 || t_w1.shape[0] != n_vocab || t_w1.shape[1] != markov_rank)
            die("twodsd_drafter: unexpected markov_w1 shape");
        auto a1 = w_alloc((size_t) n_vocab * markov_rank * 2);
        b_w1 = a1.addr;
        if (t_w1.dtype == st_dtype::bf16) {
            memcpy(a1.host, t_w1.data, (size_t) n_vocab * markov_rank * 2);
        } else {
            uint16_t * dst = (uint16_t *) a1.host;
            const size_t ne = (size_t) n_vocab * markov_rank;
            for (size_t i = 0; i < ne; ++i) dst[i] = f32_to_bf16(t_w1.read_f32(i));
        }

        const auto & t_w2 = sf.get("markov_head.markov_w2.weight");
        if (t_w2.shape.size() != 2 || t_w2.shape[0] != n_vocab || t_w2.shape[1] != markov_rank)
            die("twodsd_drafter: unexpected markov_w2 shape");

        if (use_hot_vocab) {
            // Rank tokens by ||W1[v]||^2 (learned token frequency proxy), always preserving specials & ASCII 0..255.
            std::vector<float> scores((size_t) n_vocab, 0.0f);
            parallel_rows(n_vocab, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    float s = 0.0f;
                    const size_t base = (size_t) r * markov_rank;
                    for (int j = 0; j < markov_rank; ++j) {
                        const float v = t_w1.read_f32(base + j);
                        s += v * v;
                    }
                    scores[(size_t) r] = s;
                }
            });
            for (int v = 0; v < std::min(256, n_vocab); ++v) scores[v] = 1e30f;
            if (M.file && M.file->has("tokenizer.ggml.token_type")) {
                const auto & tt = M.file->get_int_arr("tokenizer.ggml.token_type");
                for (size_t v = 0; v < std::min(tt.size(), (size_t) n_vocab); ++v) {
                    if (tt[v] == 3 || tt[v] == 4) scores[v] = 1e30f;
                }
            }
            std::vector<uint32_t> hot_ids((size_t) n_vocab);
            for (int v = 0; v < n_vocab; ++v) hot_ids[v] = (uint32_t) v;
            std::nth_element(hot_ids.begin(), hot_ids.begin() + draft_n_vocab, hot_ids.end(),
                             [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
            hot_ids.resize((size_t) draft_n_vocab);
            std::sort(hot_ids.begin(), hot_ids.end());

            auto ah = w_alloc((size_t) draft_n_vocab * 4);
            memcpy(ah.host, hot_ids.data(), (size_t) draft_n_vocab * 4);
            b_hot_ids = ah.addr;

            // Upload compact Q8_0 W2_hot [draft_n_vocab, markov_rank]
            const int64_t nb = markov_rank / 32;
            auto aq = w_alloc((size_t) draft_n_vocab * nb * 32);
            auto as = w_alloc((size_t) draft_n_vocab * nb * 2);
            b_w2_q = aq.addr;
            b_w2_s = as.addr;
            parallel_rows(draft_n_vocab, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    const uint32_t src_r = hot_ids[(size_t) r];
                    const int64_t g0 = r * nb;
                    for (int64_t b = 0; b < nb; ++b) {
                        float tmp[32], amax = 0.0f;
                        const size_t base = (size_t) src_r * markov_rank + (size_t) b * 32;
                        for (int i = 0; i < 32; ++i) {
                            const float v = t_w2.read_f32(base + i);
                            tmp[i] = v;
                            amax = std::max(amax, std::abs(v));
                        }
                        const float d = amax / 127.0f;
                        const float id = d > 0.0f ? 1.0f / d : 0.0f;
                        const uint16_t dh = f32_to_fp16(d);
                        memcpy(as.host + (g0 + b) * 2, &dh, 2);
                        int8_t * dst = (int8_t *) (aq.host + (g0 + b) * 32);
                        for (int i = 0; i < 32; ++i)
                            dst[i] = (int8_t) std::clamp((int) std::lrintf(tmp[i] * id), -127, 127);
                    }
                }
            });

            // Gather compact draft_output [draft_n_vocab, n_embd] from M.output on GPU (<1 ms)
            draft_output = M.output;
            draft_output.M = (uint32_t) draft_n_vocab;
            draft_output.es_q = (uint64_t) draft_n_vocab * out_row_q;
            draft_output.es_s = (uint64_t) draft_n_vocab * out_row_s;
            draft_output.es_h = (uint64_t) draft_n_vocab * out_row_h;
            draft_output.q = w_alloc(draft_output.es_q).addr;
            draft_output.s = out_row_s ? w_alloc(draft_output.es_s).addr : 0ul;
            draft_output.h = out_row_h ? w_alloc(draft_output.es_h).addr : 0ul;

            VkCommandBuffer gcb = vk.begin();
            auto gather_plane = [&](uint64_t src, uint64_t dst, size_t rbytes) {
                if (!rbytes) return;
                const uint32_t dim_u32 = (uint32_t) (rbytes / 4);
                constexpr int CHUNK = 16384;
                for (int off = 0; off < draft_n_vocab; off += CHUNK) {
                    const int cnt = std::min(CHUNK, draft_n_vocab - off);
                    gather_push gp{src, dst + (uint64_t) off * rbytes, b_hot_ids + (uint64_t) off * 4,
                                   dim_u32, (uint32_t) cnt, dim_u32, 0u, dim_u32, 0u, 0u, 0u};
                    dispatch(gcb, E.pipe("tree_gather_f32", 256, 16), &gp, sizeof(gp),
                             (dim_u32 + 255) / 256, (uint32_t) cnt, 1, false);
                }
            };
            gather_plane(M.output.q, draft_output.q, out_row_q);
            gather_plane(M.output.s, draft_output.s, out_row_s);
            gather_plane(M.output.h, draft_output.h, out_row_h);
            vk.end(gcb);
            vk.submit_wait(gcb);
            vk.free_cmd(gcb);
        } else {
            gpu_mat m_w2 = upload_q8({&t_w2});
            b_w2_q = m_w2.q;
            b_w2_s = m_w2.s;
        }

        if (has_confidence) {
            const auto & t_cw = sf.get("confidence_head.proj.weight");
            const auto & t_cb = sf.get("confidence_head.proj.bias");
            b_conf_w = upload_f32(t_cw);
            conf_b = t_cb.read_f32(0);
        }
    }

    // 4. Allocate persistent verified prefix KV caches (full attention across n_ctx)
    kv_bufs.resize(n_layer);
    k_cache.resize(n_layer);
    v_cache.resize(n_layer);
    size_t kv_total = 0;
    const size_t half = align256((size_t) n_ctx * n_head_kv * head_dim * 2);
    for (int l = 0; l < n_layer; ++l) {
        kv_bufs[l] = vk.alloc(2 * half, "2dsd drafter kv");
        k_cache[l] = kv_bufs[l].addr;
        v_cache[l] = kv_bufs[l].addr + half;
        kv_total += 2 * half;
    }

    // 5. Allocate reusable in-flight span KV buffer across all layers
    const size_t span_half = align256((size_t) MAX_TOTAL_SPAN * n_head_kv * head_dim * 2);
    span_kv_buf = vk.alloc((size_t) n_layer * 2 * span_half, "2dsd drafter span kv");
    sk_cache.resize(n_layer);
    sv_cache.resize(n_layer);
    for (int l = 0; l < n_layer; ++l) {
        sk_cache[l] = span_kv_buf.addr + (size_t) l * 2 * span_half;
        sv_cache[l] = sk_cache[l] + span_half;
    }

    // 6. Allocate scratch activation buffer
    size_t off = 0;
    auto take = [&](size_t bytes) { size_t o = off; off += align256(bytes); return o; };
    const size_t max_ctx = (size_t) std::max(MAX_CTX_CHUNK, MAX_TOTAL_SPAN);

    size_t o_span_feat = take((size_t) MAX_TOTAL_SPAN * feat_dim * 4);
    size_t o_fcq = take(max_ctx * blob((uint32_t) feat_dim));
    size_t o_fc16 = take(max_ctx * feat_dim * 2);
    size_t o_ctx_raw = take(max_ctx * n_embd * 4);
    size_t o_ctx_norm = take(max_ctx * n_embd * 4);
    size_t o_ctx_normq = take(max_ctx * blob((uint32_t) n_embd));
    size_t o_ctx16 = take(max_ctx * n_embd * 2);
    size_t o_kv_tmp = take(max_ctx * 2048 * 4);

    size_t o_x = take((size_t) MAX_TOTAL_Q * n_embd * 4);
    size_t o_tmp = take((size_t) MAX_TOTAL_Q * n_embd * 4);
    size_t o_x_norm = take((size_t) MAX_TOTAL_Q * n_embd * 4);
    size_t o_xq = take((size_t) MAX_TOTAL_Q * blob((uint32_t) n_embd));
    size_t o_x16 = take((size_t) MAX_TOTAL_Q * std::max(n_embd, 3072) * 2);
    size_t o_qkv = take((size_t) MAX_TOTAL_Q * 5120 * 4);
    size_t o_part = take((size_t) MAX_TOTAL_Q * n_head * NSPLIT_MAX * 130 * 4);
    size_t o_attnq = take((size_t) MAX_TOTAL_Q * blob(3072));
    size_t o_gu = take((size_t) MAX_TOTAL_Q * 18432 * 4);
    size_t o_actq = take((size_t) MAX_TOTAL_Q * blob(9216));

    size_t o_hid_f32 = take((size_t) MAX_TOTAL_SLOTS * n_embd * 4);
    size_t o_hidq = take((size_t) MAX_TOTAL_SLOTS * blob((uint32_t) n_embd));
    size_t o_hid16 = take((size_t) MAX_TOTAL_SLOTS * n_embd * 2);
    size_t o_base_logits = take((size_t) MAX_TOTAL_SLOTS * draft_n_vocab * 4);

    size_t o_qpos = take((size_t) MAX_TOTAL_Q * 4);
    size_t o_span_pos = take((size_t) MAX_TOTAL_SPAN * 4);
    size_t o_leaves = take((size_t) MAX_BATCH_LEAVES * 16);
    size_t o_slot_src = take((size_t) MAX_TOTAL_SLOTS * 4);
    size_t o_prev = take((size_t) MAX_BATCH_LEAVES * 4);
    size_t o_leaf_info = take((size_t) MAX_BATCH_LEAVES * 8);
    size_t o_wg_max_v = take((size_t) MAX_BATCH_LEAVES * 256 * 4);
    size_t o_wg_max_i = take((size_t) MAX_BATCH_LEAVES * 256 * 4);
    o_ind = take((size_t) (1 + MAX_BLOCK) * 12);

    act_buf = vk.alloc(off, "2dsd drafter act");
    const uint64_t ba = act_buf.addr;
    b_span_feat = ba + o_span_feat;
    b_fcq = ba + o_fcq; b_fc16 = ba + o_fc16;
    b_ctx_raw = ba + o_ctx_raw; b_ctx_norm = ba + o_ctx_norm;
    b_ctx_normq = ba + o_ctx_normq; b_ctx16 = ba + o_ctx16; b_kv_tmp = ba + o_kv_tmp;
    b_x = ba + o_x; b_tmp = ba + o_tmp; b_x_norm = ba + o_x_norm;
    b_xq = ba + o_xq; b_x16 = ba + o_x16; b_qkv = ba + o_qkv;
    b_part = ba + o_part; b_attnq = ba + o_attnq; b_gu = ba + o_gu; b_actq = ba + o_actq;
    b_hid_f32 = ba + o_hid_f32; b_hidq = ba + o_hidq; b_hid16 = ba + o_hid16;
    b_base_logits = ba + o_base_logits;
    b_qpos = ba + o_qpos; b_span_pos = ba + o_span_pos; b_leaves = ba + o_leaves;
    b_slot_src = ba + o_slot_src; b_prev = ba + o_prev; b_leaf_info = ba + o_leaf_info;
    b_wg_max_v = ba + o_wg_max_v; b_wg_max_i = ba + o_wg_max_i; b_ind = ba + o_ind;

    h_x = (float *) (act_buf.host + o_x);
    h_qpos = (uint32_t *) (act_buf.host + o_qpos);
    h_span_pos = (uint32_t *) (act_buf.host + o_span_pos);
    h_leaves = (uint32_t *) (act_buf.host + o_leaves);
    h_slot_src = (uint32_t *) (act_buf.host + o_slot_src);
    h_prev = (uint32_t *) (act_buf.host + o_prev);
    h_leaf_info = (uint32_t *) (act_buf.host + o_leaf_info);

    // Host-cached output buffer for drafted tokens & confidences
    const size_t o_toks = 0;
    const size_t o_conf = align256((size_t) MAX_TOTAL_SLOTS * 4);
    out_buf = vk.alloc(o_conf + align256((size_t) MAX_TOTAL_SLOTS * 4), "2dsd drafter out", /*host_read=*/true);
    b_out_toks = out_buf.addr + o_toks;
    b_out_conf = out_buf.addr + o_conf;
    h_out_toks = (uint32_t *) (out_buf.host + o_toks);
    h_out_conf = (float *) (out_buf.host + o_conf);

    if (verbose) {
        fprintf(stderr, "2dsd drafter: %d layers, block %d, feat %d (%zu taps%s), %s%s, vocab %d%s, weights %.0f MiB, kv %.0f MiB, act %.0f MiB, ready in %.2f s\n",
                n_layer, block_size, feat_dim, feature_layers.size(), final_feature ? "+final" : "",
                has_dspark ? "dspark-vanilla" : "dflash", has_confidence ? "+conf" : "",
                draft_n_vocab, b_hot_ids ? " (hot)" : "",
                w_used / 1048576.0, kv_total / 1048576.0, act_buf.size / 1048576.0, now_s() - t0);
    }
}

twodsd_drafter::~twodsd_drafter() {
    vk.free(weights_buf);
    for (auto & b : kv_bufs) vk.free(b);
    vk.free(span_kv_buf);
    vk.free(act_buf);
    vk.free(out_buf);
}

void twodsd_drafter::dispatch(VkCommandBuffer cb, const vk_pipeline & p, const void * push, size_t push_bytes,
                              uint32_t gx, uint32_t gy, uint32_t gz, bool barrier) {
    uint8_t buf[192]{};
    memcpy(buf, push, std::min(push_bytes, sizeof(buf)));
    vk.dispatch(cb, p, buf, gx, gy, gz);
    if (barrier) vk.barrier(cb);
}

void twodsd_drafter::dispatch_indirect(VkCommandBuffer cb, const vk_pipeline & p, const void * push, size_t push_bytes,
                                       size_t ind_off, bool barrier) {
    uint8_t buf[192]{};
    memcpy(buf, push, std::min(push_bytes, sizeof(buf)));
    vk.dispatch_indirect(cb, p, buf, act_buf.buf, ind_off);
    if (barrier) vk.barrier(cb);
}

void twodsd_drafter::mvq_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X, uint32_t xstride, uint64_t Y,
                             uint32_t ystride, uint32_t M_rows, int n, bool barrier, size_t ind_off) {
    mv_push p{};
    p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid;
    p.X0 = X; p.X1 = X; p.X2 = X;
    p.Y = Y; p.K = w.K; p.M = M_rows ? M_rows : w.M; p.b1 = p.M; p.b2 = p.M;
    p.xstride = xstride; p.ystride = ystride; p.blk_row = w.blk_row; p.yoff = 0; p.ntok = (uint32_t) n;
    const uint32_t r = n == 1 ? R_ROWS : 1u;
    const uint32_t lpr = lpr_for(w.type, w.K), rows = MV_WG / lpr * r;
    const auto & pipe = E.pipe(mvq_name(w.type, n == 1 ? 1 : engine::NT, 0, lpr, r), MV_WG, 16);
    if (ind_off != SIZE_MAX) dispatch_indirect(cb, pipe, &p, sizeof(p), ind_off, barrier);
    else dispatch(cb, pipe, &p, sizeof(p), (p.M + rows - 1) / rows, 1, 1, barrier);
}

void twodsd_drafter::xmx_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X16, uint32_t xstride, uint32_t r_end,
                             uint64_t Y, uint32_t ystride, int n, bool barrier, size_t ind_off) {
    xmx_push p{};
    p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid; p.X = X16; p.Y = Y;
    p.K = w.K; p.M = r_end; p.blk_row = w.blk_row; p.ntok = (uint32_t) n;
    p.xstride = xstride; p.ystride = ystride; p.yoff = 0; p.r_begin = 0;
    const auto & pipe = E.pipe(std::string("mm_dense_") + tname(w.type), 256, 8);
    if (ind_off != SIZE_MAX) dispatch_indirect(cb, pipe, &p, sizeof(p), ind_off, barrier);
    else dispatch(cb, pipe, &p, sizeof(p), ((uint32_t) n + 127) / 128, (r_end + 63) / 64, 1, barrier);
}

void twodsd_drafter::to_f16_run(VkCommandBuffer cb, uint64_t X, uint32_t n_elems, uint64_t Y, bool barrier) {
    struct { uint64_t X, Y; uint32_t n8, pad; } p{X, Y, n_elems / 8, 0};
    dispatch(cb, E.pipe("to_f16", 256, 16), &p, sizeof(p), (p.n8 + 255) / 256, 1, 1, barrier);
}

void twodsd_drafter::project_context_cb(VkCommandBuffer cb, uint64_t feat_addr, uint32_t feat_stride_floats, int n,
                                        uint64_t pos_addr, uint32_t pos0, uint32_t dst0, bool to_prefix) {
    const bool use_xmx = (n > engine::NT) && vk.has_coopmat && (feat_stride_floats == (uint32_t) feat_dim);
    // 1. fc: [n, feat_dim] -> [n, 2304]
    if (use_xmx) {
        to_f16_run(cb, feat_addr, (uint32_t) n * feat_dim, b_fc16);
        xmx_run(cb, fc, b_fc16, (uint32_t) feat_dim, (uint32_t) n_embd, b_ctx_raw, (uint32_t) n_embd, n);
    } else {
        fc_quant_push qp{feat_addr, b_fcq, (uint32_t) feat_dim, (uint32_t) n, feat_stride_floats, 0u};
        dispatch(cb, E.pipe("twodsd_fc_quant", 256, 32), &qp, sizeof(qp), (uint32_t) (feat_dim + 255) / 256, (uint32_t) n);
        mvq_run(cb, fc, b_fcq, blob((uint32_t) feat_dim), b_ctx_raw, (uint32_t) n_embd, (uint32_t) n_embd, n);
    }

    // 2. hidden_norm
    elem_norm_push np{b_ctx_raw, 0ul, b_hidden_norm, use_xmx ? b_ctx_norm : 0ul, use_xmx ? 0ul : b_ctx_normq, 0u, 0u};
    dispatch(cb, E.pipe("dspark_elem_norm", 576, 16), &np, sizeof(np), (uint32_t) n);
    if (use_xmx) to_f16_run(cb, b_ctx_norm, (uint32_t) n * n_embd, b_ctx16);

    // 3. Per-layer KV projection + K RMSNorm + NeoX RoPE + f16 store
    for (int l = 0; l < n_layer; ++l) {
        const auto & L = layers[l];
        if (use_xmx) {
            xmx_run(cb, L.kv, b_ctx16, (uint32_t) n_embd, 2048, b_kv_tmp, 2048, n);
        } else {
            mvq_run(cb, L.kv, b_ctx_normq, blob((uint32_t) n_embd), b_kv_tmp, 2048, 2048, n);
        }
        kv_rope_push kp{};
        kp.KV = b_kv_tmp;
        kp.KNORM = L.k_norm;
        kp.KC = to_prefix ? k_cache[l] : sk_cache[l];
        kp.VC = to_prefix ? v_cache[l] : sv_cache[l];
        kp.POS = pos_addr;
        kp.DST_ROW = 0ul;
        kp.pos0 = pos0;
        kp.dst0 = dst0;
        kp.n = (uint32_t) n;
        kp.rope_theta = rope_theta;
        kp.eps = eps;
        dispatch(cb, E.pipe("twodsd_kv_rope_store", 128, 16), &kp, sizeof(kp), (uint32_t) n, (uint32_t) n_head_kv);
    }
}

void twodsd_drafter::extend_prefix(uint64_t feat_addr, uint32_t feat_stride_floats, int pos0, int n) {
    if (n <= 0) return;
    if (pos0 + n > n_ctx) die("twodsd_drafter::extend_prefix: pos %d + %d > n_ctx %d", pos0, n, n_ctx);
    const double t0 = now_s();
    for (int off = 0; off < n; off += MAX_CTX_CHUNK) {
        const int c = std::min(n - off, MAX_CTX_CHUNK);
        const uint64_t src = feat_addr + (uint64_t) off * feat_stride_floats * 4;
        VkCommandBuffer cb = vk.begin();
        project_context_cb(cb, src, feat_stride_floats, c, 0ul, (uint32_t) (pos0 + off), (uint32_t) (pos0 + off), true);
        vk.end(cb);
        vk.submit_wait(cb);
        vk.free_cmd(cb);
    }
    cached_prefix = std::max(cached_prefix, pos0 + n);
    timing.extend_s += now_s() - t0;
    timing.extend_calls++;
    timing.extend_rows += n;
}

void twodsd_drafter::draft_batch_chunk(int prefix_len, const twodsd_draft_req * reqs, int n_leaves, twodsd_draft_out * outs,
                                       float conf_thresh) {
    // 1. Pack query rows, positions, leaf descriptors, span positions, and output slot indices on host
    int total_q = 0;
    int total_slots = 0;
    int max_slots = 0;

    int min_span_off = INT32_MAX;
    int max_span_end = 0;
    for (int li = 0; li < n_leaves; ++li) {
        if (reqs[li].span_len > 0) {
            min_span_off = std::min(min_span_off, reqs[li].span_off);
            max_span_end = std::max(max_span_end, reqs[li].span_off + reqs[li].span_len);
        }
    }
    const int chunk_span = (min_span_off < max_span_end) ? (max_span_end - min_span_off) : 0;
    if (chunk_span > MAX_TOTAL_SPAN) die("twodsd_drafter: chunk_span %d > %d", chunk_span, MAX_TOTAL_SPAN);
    if (chunk_span > 0) memset(h_span_pos, 0, (size_t) chunk_span * 4);

    for (int li = 0; li < n_leaves; ++li) {
        const auto & r = reqs[li];
        const int n_draft = r.k - 1;
        if (n_draft < 1 || r.k > block_size) die("twodsd_drafter: invalid k=%d (block_size=%d)", r.k, block_size);
        const int q_len = (first_slot == 1) ? r.k : n_draft;
        const int anchor_pos = prefix_len + r.span_len;
        const int rel_span_off = (r.span_len > 0) ? (r.span_off - min_span_off) : 0;

        // Span positions: [prefix_len, prefix_len + span_len)
        for (int s = 0; s < r.span_len; ++s) h_span_pos[rel_span_off + s] = (uint32_t) (prefix_len + s);

        // Block embeddings: row 0 = embed(head), rows 1..q_len-1 = mask_embd
        M.embed(r.head, h_x + (size_t) total_q * n_embd);
        h_qpos[total_q] = (uint32_t) anchor_pos;
        for (int q = 1; q < q_len; ++q) {
            memcpy(h_x + (size_t) (total_q + q) * n_embd, mask_embd.data(), (size_t) n_embd * 4);
            h_qpos[total_q + q] = (uint32_t) (anchor_pos + q);
        }

        h_leaves[li * 4 + 0] = (uint32_t) total_q;
        h_leaves[li * 4 + 1] = (uint32_t) q_len;
        h_leaves[li * 4 + 2] = (uint32_t) rel_span_off;
        h_leaves[li * 4 + 3] = (uint32_t) r.span_len;

        h_prev[li] = (uint32_t) r.head;
        h_leaf_info[li * 2 + 0] = (uint32_t) total_slots;
        h_leaf_info[li * 2 + 1] = (uint32_t) n_draft;

        for (int s = 0; s < n_draft; ++s) {
            h_slot_src[total_slots + s] = (uint32_t) (total_q + first_slot + s);
        }

        total_q += q_len;
        total_slots += n_draft;
        max_slots = std::max(max_slots, n_draft);
    }

    VkCommandBuffer cb = vk.begin();

    // 2. Project in-flight span features (if any) into sk_cache / sv_cache
    if (chunk_span > 0) {
        const uint64_t span_src = b_span_feat + (uint64_t) min_span_off * feat_dim * 4;
        project_context_cb(cb, span_src, (uint32_t) feat_dim, chunk_span, b_span_pos, 0u, 0u, false);
    }

    // 3. 5-layer bidirectional block transformer across all leaves
    const uint32_t nsplit = std::min<uint32_t>(
        NSPLIT_MAX, std::max<uint32_t>(1u, ((uint32_t) prefix_len + 127u) / 128u));
    const bool q_xmx = (total_q > 16) && vk.has_coopmat;

    for (int l = 0; l < n_layer; ++l) {
        const auto & L = layers[l];

        elem_norm_push np0{b_x, l == 0 ? 0ul : b_tmp, L.input_norm, q_xmx ? b_x_norm : 0ul, q_xmx ? 0ul : b_xq, 0u, 0u};
        dispatch(cb, E.pipe("dspark_elem_norm", 576, 16), &np0, sizeof(np0), (uint32_t) total_q);

        if (q_xmx) {
            to_f16_run(cb, b_x_norm, (uint32_t) total_q * n_embd, b_x16);
            xmx_run(cb, L.qkv, b_x16, (uint32_t) n_embd, 5120, b_qkv, 5120, total_q);
        } else {
            mvq_run(cb, L.qkv, b_xq, blob((uint32_t) n_embd), b_qkv, 5120, 5120, total_q);
        }

        qk_rope_var_push rp{b_qkv, L.q_norm, L.k_norm, b_qpos, (uint32_t) total_q, 0u, rope_theta, eps};
        dispatch(cb, E.pipe("twodsd_qk_rope_var", 128, 16), &rp, sizeof(rp), (uint32_t) total_q, (uint32_t) (n_head + n_head_kv));

        drafter_attn_push ap{};
        ap.QKV = b_qkv;
        ap.PK = k_cache[l]; ap.PV = v_cache[l];
        ap.SK = sk_cache[l]; ap.SV = sv_cache[l];
        ap.LEAVES = b_leaves; ap.PART = b_part;
        ap.prefix_len = (uint32_t) prefix_len;
        ap.nsplit = nsplit;
        ap.scale = 1.0f / sqrtf((float) head_dim);
        dispatch(cb, E.pipe("twodsd_attn", 384, 16), &ap, sizeof(ap), (uint32_t) n_head_kv, nsplit, (uint32_t) n_leaves);

        comb_push cp{b_part, b_attnq, nsplit, 0u};
        dispatch(cb, E.pipe("dspark_attn_combine", 128, 32), &cp, sizeof(cp), (uint32_t) n_head, (uint32_t) total_q);

        mvq_run(cb, L.wo, b_attnq, blob(3072), b_tmp, (uint32_t) n_embd, (uint32_t) n_embd, total_q);

        elem_norm_push np1{b_x, b_tmp, L.post_norm, q_xmx ? b_x_norm : 0ul, q_xmx ? 0ul : b_xq, 0u, 0u};
        dispatch(cb, E.pipe("dspark_elem_norm", 576, 16), &np1, sizeof(np1), (uint32_t) total_q);

        if (q_xmx) {
            to_f16_run(cb, b_x_norm, (uint32_t) total_q * n_embd, b_x16);
            xmx_run(cb, L.gate_up, b_x16, (uint32_t) n_embd, 18432, b_gu, 18432, total_q);
        } else {
            mvq_run(cb, L.gate_up, b_xq, blob((uint32_t) n_embd), b_gu, 18432, 18432, total_q);
        }

        elem_swiglu_push sp{b_gu, b_actq};
        dispatch(cb, E.pipe("dspark_elem_swiglu", 256, 32), &sp, sizeof(sp), 36, (uint32_t) total_q);

        mvq_run(cb, L.down, b_actq, blob(9216), b_tmp, (uint32_t) n_embd, (uint32_t) n_embd, total_q);
    }

    // 4. Final residual + norm across all total_q rows -> gather the total_slots draft hidden states
    elem_norm_push npf{b_x, b_tmp, b_norm, b_x_norm, 0ul, 0u, 0u};
    dispatch(cb, E.pipe("dspark_elem_norm", 576, 16), &npf, sizeof(npf), (uint32_t) total_q);

    gather_push gp{b_x_norm, b_hid_f32, b_slot_src, (uint32_t) n_embd, (uint32_t) total_slots,
                   (uint32_t) n_embd, 0u, (uint32_t) n_embd, 0u, 0u, 0u};
    dispatch(cb, E.pipe("tree_gather_f32", 256, 16), &gp, sizeof(gp), ((uint32_t) n_embd + 255) / 256, (uint32_t) total_slots);

    // 5. Project draft hidden states through target LM head (or compact hot-vocab LM head; raw logits, NO softcap!)
    // When confidence gating is enabled, pre-check conf[0] on GPU: if all leaves fail, skip LM head + all Markov scans!
    const gpu_mat & lm_mat = b_hot_ids ? draft_output : M.output;
    const bool use_gate = has_dspark && has_confidence && conf_thresh > 0.0f;
    const bool lm_xmx = (total_slots > engine::NT && vk.has_coopmat);
    if (use_gate) {
        uint32_t lm_gx = 0, lm_gy = 1;
        if (lm_xmx) {
            lm_gx = ((uint32_t) total_slots + 127u) / 128u;
            lm_gy = ((uint32_t) draft_n_vocab + 63u) / 64u;
        } else {
            const uint32_t r = total_slots == 1 ? R_ROWS : 1u;
            const uint32_t lpr = lpr_for(lm_mat.type, lm_mat.K);
            const uint32_t rows = MV_WG / lpr * r;
            lm_gx = ((uint32_t) draft_n_vocab + rows - 1u) / rows;
        }
        markov_gate_push mg{};
        mg.HID = b_hid_f32; mg.W1 = b_w1; mg.CONF_W = b_conf_w;
        mg.PREV = b_prev; mg.LEAF_INFO = b_leaf_info;
        mg.OUT_CONF = b_out_conf; mg.IND = b_ind;
        mg.n_leaves = (uint32_t) n_leaves; mg.max_slots = (uint32_t) max_slots;
        mg.lm_gx = lm_gx; mg.lm_gy = lm_gy;
        mg.conf_b = conf_b; mg.conf_thresh = conf_thresh;
        dispatch(cb, E.pipe("twodsd_markov_gate", 256, 16), &mg, sizeof(mg), 1, 1, 1, /*barrier=*/false);
        vk.barrier_full(cb);
    }

    const size_t lm_ind = use_gate ? o_ind : SIZE_MAX;
    if (lm_xmx) {
        to_f16_run(cb, b_hid_f32, (uint32_t) total_slots * n_embd, b_hid16);
        xmx_run(cb, lm_mat, b_hid16, (uint32_t) n_embd, (uint32_t) draft_n_vocab, b_base_logits, (uint32_t) draft_n_vocab, total_slots, true, lm_ind);
    } else {
        fc_quant_push hqp{b_hid_f32, b_hidq, (uint32_t) n_embd, (uint32_t) total_slots, (uint32_t) n_embd, 0u};
        dispatch(cb, E.pipe("twodsd_fc_quant", 256, 32), &hqp, sizeof(hqp), ((uint32_t) n_embd + 255) / 256, (uint32_t) total_slots);
        mvq_run(cb, lm_mat, b_hidq, blob((uint32_t) n_embd), b_base_logits, (uint32_t) draft_n_vocab, (uint32_t) draft_n_vocab, total_slots, true, lm_ind);
    }

    // 6. Sequential Markov head (+ confidence head) or plain argmax
    if (has_dspark) {
        for (int s = 0; s < max_slots; ++s) {
            markov_p0_push mp0{};
            mp0.W1 = b_w1; mp0.W2Q = b_w2_q; mp0.W2S = b_w2_s;
            mp0.BASE = b_base_logits; mp0.PREV = b_prev; mp0.LEAF_INFO = b_leaf_info;
            mp0.WG_MAX_V = b_wg_max_v; mp0.WG_MAX_I = b_wg_max_i;
            mp0.n_vocab = (uint32_t) draft_n_vocab; mp0.slot = (uint32_t) s;
            if (use_gate) {
                dispatch_indirect(cb, E.pipe("twodsd_markov_p0", 128, 16), &mp0, sizeof(mp0), o_ind + (size_t) (1 + s) * 12);
            } else {
                dispatch(cb, E.pipe("twodsd_markov_p0", 128, 16), &mp0, sizeof(mp0), 256, (uint32_t) n_leaves);
            }

            markov_p1_push mp1{};
            mp1.WG_MAX_V = b_wg_max_v; mp1.WG_MAX_I = b_wg_max_i;
            mp1.PREV = b_prev; mp1.LEAF_INFO = b_leaf_info;
            mp1.HID = b_hid_f32; mp1.W1 = b_w1; mp1.CONF_W = has_confidence ? b_conf_w : 0ul;
            mp1.OUT_TOKS = b_out_toks; mp1.OUT_CONF = b_out_conf;
            mp1.IND_NEXT = (use_gate && s + 1 < max_slots) ? (b_ind + (uint64_t) (1 + s + 1) * 12) : 0ul;
            mp1.HOT_IDS = b_hot_ids;
            mp1.slot = (uint32_t) s; mp1.max_slots = (uint32_t) max_slots;
            mp1.gate_mode = use_gate ? 1u : 0u;
            mp1.conf_b = conf_b; mp1.conf_thresh = conf_thresh;
            if (use_gate && s + 1 < max_slots) {
                dispatch(cb, E.pipe("twodsd_markov_p1", 256, 16), &mp1, sizeof(mp1), 1, (uint32_t) n_leaves, 1, /*barrier=*/false);
                vk.barrier_full(cb);
            } else {
                dispatch(cb, E.pipe("twodsd_markov_p1", 256, 16), &mp1, sizeof(mp1), 1, (uint32_t) n_leaves);
            }
        }
    } else {
        argmax_push ap{b_base_logits, b_out_toks, (uint32_t) total_slots, (uint32_t) draft_n_vocab, 0.0f, 0u};
        dispatch(cb, E.pipe("tree_softcap_argmax", 256, 16), &ap, sizeof(ap), (uint32_t) total_slots);
    }

    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);

    // 7. Unpack results on host
    int slot_cursor = 0;
    for (int li = 0; li < n_leaves; ++li) {
        const int n_draft = reqs[li].k - 1;
        outs[li].tokens.resize(n_draft);
        outs[li].confidence.resize(n_draft);
        for (int s = 0; s < n_draft; ++s) {
            if (has_dspark) {
                outs[li].tokens[s] = (int32_t) h_out_toks[li * max_slots + s];
                outs[li].confidence[s] = h_out_conf[li * max_slots + s];
            } else {
                outs[li].tokens[s] = (int32_t) h_out_toks[slot_cursor + s];
                outs[li].confidence[s] = 1.0f;
            }
        }
        slot_cursor += n_draft;
    }
}

void twodsd_drafter::draft_many(int prefix_len, const std::vector<twodsd_draft_req> & reqs, std::vector<twodsd_draft_out> & outs,
                                float conf_thresh) {
    outs.resize(reqs.size());
    if (reqs.empty()) return;
    const double t0 = now_s();
    for (size_t i = 0; i < reqs.size(); i += MAX_BATCH_LEAVES) {
        const int n = (int) std::min<size_t>(MAX_BATCH_LEAVES, reqs.size() - i);
        draft_batch_chunk(prefix_len, reqs.data() + i, n, outs.data() + i, conf_thresh);
    }
    timing.draft_s += now_s() - t0;
    timing.draft_batches++;
    timing.draft_leaves += (int) reqs.size();
}
