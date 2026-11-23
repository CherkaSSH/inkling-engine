#include "dspark.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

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

struct mix_push {
    uint64_t TAPS, ALPHA, NW[4], OUTQ, OUT16, FRNN;
    uint32_t tap_stride, ntok, pos0, frnn_ring;
};

struct kv_store_push {
    uint64_t KV, KNORM, KC, VC;
    uint32_t pos0, cells;
    float rope_theta;
    uint32_t pad0;
};

struct qk_rope_push {
    uint64_t QKV, QNORM, KNORM;
    uint32_t pos0;
    float rope_theta;
};

struct attn_push {
    uint64_t QKV, KC, VC, PART;
    uint32_t pos0, cells, window, nsplit;
    float scale;
    uint32_t pad0;
};

struct comb_push {
    uint64_t PART, OUTQ;
    uint32_t nsplit, pad0;
};

struct elem_norm_push {
    uint64_t X, ADD, NW, O, OQ;
    uint32_t x_off, pad0;
};

struct elem_swiglu_push {
    uint64_t GU, OQ;
};

struct elem_fold_push {
    uint64_t SRC, WQ, WS;
    uint32_t n_vocab, blk_off;
};

struct rnn_static_push {
    uint64_t WRNN, BIAS, HID, FRNN, STATIC;
    uint32_t frnn_slot, pad0;
};

struct rnn_step_push {
    uint64_t WRNN, W1, STATIC, STATE, PREV, LATENT_Q8;
    uint32_t step, pad0;
};

struct markov_p0_push {
    uint64_t WQ, WS, BFOLD, BASE, LATENT_Q8, LOGITS, WG_MAX_V, WG_MAX_I;
    uint32_t n_vocab;
    float softcap, inv_temp;
    uint32_t pad0;
};

struct markov_p1_push {
    uint64_t WG_MAX_V, WG_MAX_I, PREV, OUT_TOKS, CAND_V, CAND_I, CAND_CNT;
    uint32_t step;
    float inv_temp;
};

struct markov_p2_push {
    uint64_t LOGITS, CAND_V, CAND_I, CAND_CNT;
    uint32_t n_vocab;
    float inv_temp;
};

struct markov_p3_push {
    uint64_t CAND_V, CAND_I, CAND_CNT, PREV, OUT_TOKS, OUT_DRAWS;
    uint32_t step;
    float inv_temp, uniform_u;
    uint32_t pad0;
};

static constexpr uint32_t MV_WG = 64;
static constexpr uint32_t R_ROWS = 2;
static constexpr uint32_t blob(uint32_t K) { return K + K / 2; }

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const char * tname(uint32_t t) {
    switch (t) {
        case T_Q4_K: return "Q4_K"; case T_Q6_K: return "Q6_K"; case T_Q8_0: return "Q8_0";
        case T_Q5_0: return "Q5_0"; case T_Q2_0: return "Q2_0"; case T_IQ1_S: return "IQ1_S";
        case T_NVFP4: return "NVFP4"; case T_BF16: return "BF16"; case T_F16: return "F16";
    }
    die("dspark: no kernel for weight type %u", t);
}

static uint32_t unit_of(uint32_t t) {
    switch (t) {
        case T_Q4_K: case T_Q8_0: case T_Q5_0: return 32;
        case T_Q6_K: case T_Q2_0: case T_IQ1_S: case T_NVFP4: case T_BF16: case T_F16: return 16;
    }
    die("dspark: no unit size for type %u", t);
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

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

} // namespace

dspark::alloc_t dspark::w_alloc(size_t bytes) {
    bytes = align256(bytes);
    if (w_used + bytes > weights_buf.size) die("dspark: weights buffer overflow (%zu + %zu > %zu)", w_used, bytes, weights_buf.size);
    alloc_t a{weights_buf.addr + w_used, weights_buf.host + w_used};
    w_used += bytes;
    return a;
}

uint64_t dspark::upload_f32(const gguf_tensor & t) {
    auto a = w_alloc((size_t) t.nelements() * 4);
    if (t.type == T_F32) {
        memcpy(a.host, t.data, t.nbytes);
    } else if (t.type == T_BF16) {
        const uint16_t * s = (const uint16_t *) t.data;
        float * d = (float *) a.host;
        for (int64_t i = 0; i < t.nelements(); ++i) d[i] = bf16_to_f32(s[i]);
    } else if (t.type == T_F16) {
        const uint16_t * s = (const uint16_t *) t.data;
        float * d = (float *) a.host;
        for (int64_t i = 0; i < t.nelements(); ++i) d[i] = fp16_to_f32(s[i]);
    } else {
        die("dspark: %s unsupported float tensor type %s", t.name.c_str(), qtype(t.type).name);
    }
    return a.addr;
}

gpu_mat dspark::upload_mat(const std::vector<const gguf_tensor *> & parts) {
    const gguf_tensor & p0 = *parts[0];
    gpu_mat m;
    m.K = (uint32_t) p0.ne[0];
    int64_t M_rows = 0;
    for (auto * p : parts) {
        if (p->ne[0] != p0.ne[0] || p->type != p0.type) die("dspark: mat group mismatch at %s", p->name.c_str());
        M_rows += p->ne[1];
    }
    m.M = (uint32_t) M_rows;

    // Quantize BF16/F16/F32 draft layer weights to Q8_0 on the fly so all draft kernels use uniform DP4A/XMX paths.
    if (p0.type == T_BF16 || p0.type == T_F16 || p0.type == T_F32) {
        m.type = T_Q8_0;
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
            const int64_t rows = p->ne[1];
            parallel_rows(rows, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    const int64_t g0 = (row0 + r) * nb;
                    for (int64_t b = 0; b < nb; ++b) {
                        float tmp[32], amax = 0.0f;
                        const int64_t base = r * m.K + b * 32;
                        for (int i = 0; i < 32; ++i) {
                            float v = 0.0f;
                            if (p->type == T_BF16) v = bf16_to_f32(((const uint16_t *) p->data)[base + i]);
                            else if (p->type == T_F16) v = fp16_to_f32(((const uint16_t *) p->data)[base + i]);
                            else v = ((const float *) p->data)[base + i];
                            tmp[i] = v;
                            amax = std::max(amax, std::abs(v));
                        }
                        const float d = amax / 127.0f;
                        const float id = d > 0.0f ? 1.0f / d : 0.0f;
                        const uint16_t dh = f32_to_fp16(d);
                        memcpy(as.host + (g0 + b) * 2, &dh, 2);
                        int8_t * dst = (int8_t *) (aq.host + (g0 + b) * 32);
                        for (int i = 0; i < 32; ++i) dst[i] = (int8_t) std::clamp((int) std::lrintf(tmp[i] * id), -127, 127);
                    }
                }
            });
            row0 += rows;
        }
        return m;
    }

    m.type = p0.type;
    const auto & qi = qtype(m.type);
    m.blk_row = m.K / qi.block_elems;
    const int64_t nb = m.blk_row;
    size_t bq = 0, bs = 0, bh = 0;
    switch (m.type) {
        case T_Q4_K: bq = 144; break;
        case T_Q6_K: bq = 212; break;
        case T_Q8_0: bq = 32; bs = 2; break;
        case T_Q5_0: bq = 16; bs = 2; bh = 4; break;
        case T_Q2_0: bq = 16; bs = 2; break;
        case T_IQ1_S: bq = 32; bs = 2; bh = 16; break;
        default: die("dspark: %s unsupported weight type %s", p0.name.c_str(), qi.name);
    }
    m.es_q = (uint64_t) M_rows * nb * bq;
    m.es_s = (uint64_t) M_rows * nb * bs;
    m.es_h = (uint64_t) M_rows * nb * bh;
    auto aq = w_alloc(m.es_q);
    m.q = aq.addr;
    alloc_t as{0, nullptr}, ah{0, nullptr};
    if (bs) { as = w_alloc(m.es_s); m.s = as.addr; }
    if (bh) { ah = w_alloc(m.es_h); m.h = ah.addr; }

    int64_t row0 = 0;
    for (auto * p : parts) {
        const int64_t rows = p->ne[1];
        const size_t src_row = row_bytes(m.type, p->ne[0]);
        parallel_rows(rows, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t * src = p->data + r * src_row;
                const int64_t g0 = (row0 + r) * nb;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t * blk = src + b * qi.block_bytes;
                    const int64_t g = g0 + b;
                    switch (m.type) {
                        case T_Q4_K: memcpy(aq.host + g * 144, blk, 144); break;
                        case T_Q6_K: memcpy(aq.host + g * 212, blk, 210); memset(aq.host + g * 212 + 210, 0, 2); break;
                        case T_Q8_0: memcpy(as.host + g * 2, blk, 2); memcpy(aq.host + g * 32, blk + 2, 32); break;
                        case T_Q5_0: memcpy(as.host + g * 2, blk, 2); memcpy(ah.host + g * 4, blk + 2, 4); memcpy(aq.host + g * 16, blk + 6, 16); break;
                        case T_Q2_0: {
                            memcpy(as.host + g * 2, blk, 2);
                            for (int wi = 0; wi < 4; ++wi) {
                                uint32_t src_w, dst_w = 0;
                                memcpy(&src_w, blk + 2 + wi * 4, 4);
                                for (int e = 0; e < 16; ++e) dst_w |= ((src_w >> (2 * e)) & 3u) << (8 * (e % 4) + 2 * (e / 4));
                                memcpy(aq.host + g * 16 + wi * 4, &dst_w, 4);
                            }
                        } break;
                        case T_IQ1_S: memcpy(as.host + g * 2, blk, 2); memcpy(aq.host + g * 32, blk + 2, 32); memcpy(ah.host + g * 16, blk + 34, 16); break;
                    }
                }
            }
        });
        row0 += rows;
    }
    return m;
}

void dspark::dispatch(VkCommandBuffer cb, const vk_pipeline & p, const void * push, size_t push_bytes,
                      uint32_t gx, uint32_t gy, uint32_t gz, bool barrier) {
    uint8_t buf[192]{};
    memcpy(buf, push, std::min(push_bytes, sizeof(buf)));
    vk.dispatch(cb, p, buf, gx, gy, gz);
    if (barrier) vk.barrier(cb);
}

void dspark::mvq_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X, uint32_t xstride, uint64_t Y,
                     uint32_t ystride, uint32_t M_rows, int n, bool barrier) {
    mv_push p{};
    p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid;
    p.X0 = X; p.X1 = X; p.X2 = X;
    p.Y = Y; p.K = w.K; p.M = M_rows ? M_rows : w.M; p.b1 = p.M; p.b2 = p.M;
    p.xstride = xstride; p.ystride = ystride; p.blk_row = w.blk_row; p.yoff = 0; p.ntok = (uint32_t) n;
    const uint32_t r = n == 1 ? R_ROWS : 1u;
    const uint32_t lpr = lpr_for(w.type, w.K), rows = MV_WG / lpr * r;
    dispatch(cb, E.pipe(mvq_name(w.type, n == 1 ? 1 : engine::NT, 0, lpr, r), MV_WG, 16),
             &p, sizeof(p), (p.M + rows - 1) / rows, 1, 1, barrier);
}

void dspark::xmx_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X16, uint32_t xstride, uint32_t r_end,
                     uint64_t Y, uint32_t ystride, int n, bool barrier) {
    xmx_push p{};
    p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid; p.X = X16; p.Y = Y;
    p.K = w.K; p.M = r_end; p.blk_row = w.blk_row; p.ntok = (uint32_t) n;
    p.xstride = xstride; p.ystride = ystride; p.yoff = 0; p.r_begin = 0;
    dispatch(cb, E.pipe(std::string("mm_dense_") + tname(w.type), 256, 8),
             &p, sizeof(p), ((uint32_t) n + 127) / 128, (r_end + 63) / 64, 1, barrier);
}

void dspark::fold_output_proj(const gguf_tensor & w_ho, const gguf_tensor & b_ho) {
    // Fold W_fold = M.output[n_vocab, 2304] @ dspark_hidden_out.weight[2304, 256] into Q8_0 [n_vocab, 256]
    // and b_fold = M.output[n_vocab, 2304] @ dspark_hidden_out.bias[2304] into f32 [n_vocab].
    if (w_ho.ne[0] != markov_rank || w_ho.ne[1] != n_embd)
        die("dspark: unexpected dspark_hidden_out.weight shape [%lld, %lld]", (long long) w_ho.ne[0], (long long) w_ho.ne[1]);
    if (b_ho.ne[0] != n_embd)
        die("dspark: unexpected dspark_hidden_out.bias shape [%lld]", (long long) b_ho.ne[0]);

    const size_t y_bytes = align256((size_t) 64 * n_vocab * 4);
    const size_t x_bytes = align256((size_t) 64 * n_embd * 2);
    const size_t xq_bytes = align256((size_t) 64 * blob(n_embd));
    vk_buffer tmp = vk.alloc(y_bytes + x_bytes + xq_bytes, "dspark fold tmp");
    const uint64_t y_addr = tmp.addr;
    const uint64_t x16_addr = tmp.addr + y_bytes;
    const uint64_t xq_addr = tmp.addr + y_bytes + x_bytes;
    uint16_t * h_x16 = (uint16_t *) (tmp.host + y_bytes);
    uint8_t * h_xq = tmp.host + y_bytes + x_bytes;

    auto read_ho_w = [&](int e, int c) -> float {
        const size_t idx = (size_t) e * markov_rank + c;
        if (w_ho.type == T_BF16) return bf16_to_f32(((const uint16_t *) w_ho.data)[idx]);
        if (w_ho.type == T_F16) return fp16_to_f32(((const uint16_t *) w_ho.data)[idx]);
        if (w_ho.type == T_F32) return ((const float *) w_ho.data)[idx];
        die("dspark: unsupported dspark_hidden_out.weight type %s", qtype(w_ho.type).name);
    };
    auto read_ho_b = [&](int e) -> float {
        if (b_ho.type == T_F32) return ((const float *) b_ho.data)[e];
        if (b_ho.type == T_BF16) return bf16_to_f32(((const uint16_t *) b_ho.data)[e]);
        if (b_ho.type == T_F16) return fp16_to_f32(((const uint16_t *) b_ho.data)[e]);
        die("dspark: unsupported dspark_hidden_out.bias type %s", qtype(b_ho.type).name);
    };

    auto quantize_col_q8_1 = [&](int col, const float * v) {
        uint8_t * dst = h_xq + (size_t) col * blob(n_embd);
        int8_t * qi = (int8_t *) dst;
        float * meta = (float *) (dst + n_embd);
        for (int b = 0; b < n_embd / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(v[b * 32 + i]));
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            for (int h = 0; h < 2; ++h) {
                int s16 = 0;
                for (int i = 0; i < 16; ++i) {
                    int q = std::clamp((int) std::lrintf(v[b * 32 + h * 16 + i] * id), -127, 127);
                    qi[b * 32 + h * 16 + i] = (int8_t) q;
                    s16 += q;
                }
                meta[(b * 2 + h) * 2 + 0] = d;
                meta[(b * 2 + h) * 2 + 1] = d * (float) s16;
            }
        }
    };

    const bool use_xmx = vk.has_coopmat;
    std::vector<float> col_f32(n_embd);

    for (int chunk = 0; chunk < 4; ++chunk) {
        const int c0 = chunk * 64;
        for (int c = 0; c < 64; ++c) {
            for (int e = 0; e < n_embd; ++e) {
                const float v = read_ho_w(e, c0 + c);
                col_f32[e] = v;
                h_x16[c * n_embd + e] = f32_to_fp16(v);
            }
            if (!use_xmx) quantize_col_q8_1(c, col_f32.data());
        }
        VkCommandBuffer cb = vk.begin();
        if (use_xmx) {
            xmx_run(cb, M.output, x16_addr, (uint32_t) n_embd, (uint32_t) n_vocab, y_addr, (uint32_t) n_vocab, 64);
        } else {
            mvq_run(cb, M.output, xq_addr, blob(n_embd), y_addr, (uint32_t) n_vocab, (uint32_t) n_vocab, 64);
        }
        elem_fold_push fp{y_addr, b_wfold_q, b_wfold_s, (uint32_t) n_vocab, (uint32_t) (chunk * 2)};
        dispatch(cb, E.pipe("dspark_elem_fold", 0, 32), &fp, sizeof(fp), ((uint32_t) n_vocab + 3) / 4);
        vk.end(cb);
        vk.submit_wait(cb);
        vk.free_cmd(cb);
    }

    // b_fold = M.output @ b_ho
    for (int e = 0; e < n_embd; ++e) {
        const float v = read_ho_b(e);
        col_f32[e] = v;
        h_x16[e] = f32_to_fp16(v);
    }
    if (!use_xmx) quantize_col_q8_1(0, col_f32.data());
    {
        VkCommandBuffer cb = vk.begin();
        if (use_xmx) {
            xmx_run(cb, M.output, x16_addr, (uint32_t) n_embd, (uint32_t) n_vocab, b_bfold, (uint32_t) n_vocab, 1);
        } else {
            mvq_run(cb, M.output, xq_addr, blob(n_embd), b_bfold, (uint32_t) n_vocab, (uint32_t) n_vocab, 1);
        }
        vk.end(cb);
        vk.submit_wait(cb);
        vk.free_cmd(cb);
    }

    vk.free(tmp);
}

dspark::dspark(const std::string & path, model & target, engine & eng, vk_context & vk_, int n_ctx_, bool verbose)
    : M(target), E(eng), vk(vk_), n_ctx(n_ctx_) {
    const double t0 = now_s();
    gguf_file f(path);
    const std::string arch = f.get_str("general.architecture");
    if (arch != "dflash") die("dspark: expected architecture 'dflash', got '%s'", arch.c_str());

    auto key = [&](const char * k) { return arch + "." + k; };
    n_layer = (int) f.get_int(key("block_count"));
    n_embd = (int) f.get_int(key("embedding_length"));
    n_ff = (int) f.get_int(key("feed_forward_length"));
    n_head = (int) f.get_int(key("attention.head_count"));
    n_head_kv = (int) f.get_int(key("attention.head_count_kv"));
    head_dim = (int) f.get_int(key("attention.key_length"));
    rope_theta = (float) f.get_float(key("rope.freq_base"), 1e6);
    softcap = (float) f.get_float(key("final_logit_softcapping"), target.hp.softcap);
    block_size = (int) f.get_int(key("block_size"), BLOCK);
    swa_window = (int) f.get_int(key("attention.sliding_window"), 1024);
    swa_cells = swa_window + engine::MAX_T;
    n_vocab = target.hp.n_vocab;

    if (n_layer != 3 || n_embd != 2304 || n_ff != 9216 || n_head != 24 || n_head_kv != 8 || head_dim != 128 || block_size != BLOCK)
        die("dspark: unsupported drafter dimensions (L=%d E=%d FF=%d H=%d/%d D=%d B=%d)",
            n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, block_size);

    std::vector<bool> swa_pat(n_layer, false);
    if (f.has(key("attention.sliding_window_pattern"))) {
        const auto & pat = f.get_bool_arr(key("attention.sliding_window_pattern"));
        for (int l = 0; l < n_layer && l < (int) pat.size(); ++l) swa_pat[l] = pat[l];
    }

    const auto & t_w1 = f.tensor("markov_w1.weight");
    const auto & t_joint_w = f.tensor("joint_proj.weight");
    const auto & t_joint_b = f.tensor("joint_proj.bias");
    const auto & t_ho_w = f.tensor("dspark_hidden_out.weight");
    const auto & t_ho_b = f.tensor("dspark_hidden_out.bias");
    const auto & t_fuse = f.tensor("dspark_fuse.weight");
    const auto & t_mask = f.tensor("mask_embd.weight");
    markov_rank = (int) t_w1.ne[0];
    if (markov_rank != 256) die("dspark: expected markov_rank 256, got %d", markov_rank);

    // Mask embedding stays on CPU for direct copy into block slots 1..7
    mask_embd.resize(n_embd);
    if (t_mask.type == T_F32) {
        memcpy(mask_embd.data(), t_mask.data, n_embd * 4);
    } else if (t_mask.type == T_BF16) {
        for (int i = 0; i < n_embd; ++i) mask_embd[i] = bf16_to_f32(((const uint16_t *) t_mask.data)[i]);
    } else if (t_mask.type == T_F16) {
        for (int i = 0; i < n_embd; ++i) mask_embd[i] = fp16_to_f32(((const uint16_t *) t_mask.data)[i]);
    } else {
        die("dspark: unsupported mask_embd type %s", qtype(t_mask.type).name);
    }

    // Compute exact weight buffer size
    size_t w_cap = 0;
    w_cap += align256(16 * 4);                                // b_alpha
    w_cap += align256(n_embd * 4) * 2;                        // dspark_norm, output_norm
    w_cap += align256((size_t) t_w1.ne[1] * markov_rank * 2); // markov_w1 BF16
    w_cap += align256((size_t) 768 * 5120 * 2);               // joint_proj F16
    w_cap += align256(768 * 4);                               // joint_proj bias F32
    w_cap += align256((size_t) n_vocab * 8 * 32);             // W_fold Q8_0 q
    w_cap += align256((size_t) n_vocab * 8 * 2);              // W_fold Q8_0 s
    w_cap += align256((size_t) n_vocab * 4);                  // b_fold F32
    // Layer tensors (generous upper bound per Q8_0 / quantized layout: max 1.125 bytes/elem)
    for (int l = 0; l < n_layer; ++l) {
        w_cap += align256(n_embd * 4) * 3 + align256(head_dim * 4) * 3;
        w_cap += align256((size_t) n_embd * 2048 * 2) + align256((size_t) n_embd * 5120 * 2) +
                 align256((size_t) 3072 * n_embd * 2) + align256((size_t) n_embd * 18432 * 2) +
                 align256((size_t) 9216 * n_embd * 2);
    }
    weights_buf = vk.alloc(w_cap, "dspark weights");

    // Softmax dspark_fuse [4, 4] along ne0 (each row sums to 1)
    {
        auto a = w_alloc(16 * 4);
        b_alpha = a.addr;
        float * dst = (float *) a.host;
        const float * src = (const float *) t_fuse.data;
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            for (int k = 0; k < 4; ++k) mx = std::max(mx, src[r * 4 + k]);
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) { dst[r * 4 + k] = expf(src[r * 4 + k] - mx); sum += dst[r * 4 + k]; }
            for (int k = 0; k < 4; ++k) dst[r * 4 + k] /= sum;
        }
    }

    b_dspark_norm = upload_f32(f.tensor("dspark_norm.weight"));
    b_output_norm = upload_f32(f.tensor("output_norm.weight"));

    // Upload markov_w1 as raw BF16 [n_vocab_padded][256]
    {
        if (t_w1.type != T_BF16) die("dspark: markov_w1.weight expected BF16, got %s", qtype(t_w1.type).name);
        auto a = w_alloc(t_w1.nbytes);
        b_w1 = a.addr;
        memcpy(a.host, t_w1.data, t_w1.nbytes);
    }

    // Upload joint_proj.weight [768][5120] as F16
    {
        if (t_joint_w.ne[0] != 5120 || t_joint_w.ne[1] != 768)
            die("dspark: unexpected joint_proj.weight shape [%lld, %lld]", (long long) t_joint_w.ne[0], (long long) t_joint_w.ne[1]);
        auto a = w_alloc((size_t) 768 * 5120 * 2);
        b_wrnn = a.addr;
        uint16_t * dst = (uint16_t *) a.host;
        if (t_joint_w.type == T_BF16) {
            const uint16_t * src = (const uint16_t *) t_joint_w.data;
            for (size_t i = 0; i < (size_t) 768 * 5120; ++i) dst[i] = f32_to_fp16(bf16_to_f32(src[i]));
        } else if (t_joint_w.type == T_F16) {
            memcpy(dst, t_joint_w.data, (size_t) 768 * 5120 * 2);
        } else if (t_joint_w.type == T_F32) {
            const float * src = (const float *) t_joint_w.data;
            for (size_t i = 0; i < (size_t) 768 * 5120; ++i) dst[i] = f32_to_fp16(src[i]);
        } else {
            die("dspark: unsupported joint_proj.weight type %s", qtype(t_joint_w.type).name);
        }
    }
    b_brnn = upload_f32(t_joint_b);

    // Allocate folded output head buffers
    b_wfold_q = w_alloc((size_t) n_vocab * 8 * 32).addr;
    b_wfold_s = w_alloc((size_t) n_vocab * 8 * 2).addr;
    b_bfold = w_alloc((size_t) n_vocab * 4).addr;

    // Upload 3 draft transformer layers
    layers.resize(n_layer);
    for (int l = 0; l < n_layer; ++l) {
        auto & L = layers[l];
        L.is_swa = swa_pat[l];
        auto tn = [&](const char * suf) { return "blk." + std::to_string(l) + "." + suf; };
        L.attn_norm = upload_f32(f.tensor(tn("attn_norm.weight")));
        L.ffn_norm = upload_f32(f.tensor(tn("ffn_norm.weight")));
        L.dflare_norm = upload_f32(f.tensor(tn("dflare_norm.weight")));
        L.q_norm = upload_f32(f.tensor(tn("attn_q_norm.weight")));
        L.k_norm = upload_f32(f.tensor(tn("attn_k_norm.weight")));
        L.k_ctx_norm = upload_f32(f.tensor(tn("attn_k_ctx_norm.weight")));
        L.kv_ctx = upload_mat({&f.tensor(tn("attn_k_ctx.weight")), &f.tensor(tn("attn_v_ctx.weight"))});
        L.qkv = upload_mat({&f.tensor(tn("attn_q.weight")), &f.tensor(tn("attn_k.weight")), &f.tensor(tn("attn_v.weight"))});
        L.wo = upload_mat({&f.tensor(tn("attn_output.weight"))});
        L.gate_up = upload_mat({&f.tensor(tn("ffn_gate.weight")), &f.tensor(tn("ffn_up.weight"))});
        L.down = upload_mat({&f.tensor(tn("ffn_down.weight"))});
    }

    // Allocate persistent KV caches + f_rnn ring
    kv_bufs.resize(n_layer);
    k_cache.resize(n_layer);
    v_cache.resize(n_layer);
    cells.resize(n_layer);
    size_t kv_total = 0;
    for (int l = 0; l < n_layer; ++l) {
        cells[l] = layers[l].is_swa ? (uint32_t) swa_cells : (uint32_t) n_ctx;
        const size_t half = align256((size_t) cells[l] * n_head_kv * head_dim * 2);
        kv_bufs[l] = vk.alloc(2 * half, "dspark kv");
        k_cache[l] = kv_bufs[l].addr;
        v_cache[l] = kv_bufs[l].addr + half;
        kv_total += 2 * half;
    }
    frnn_buf = vk.alloc((size_t) FRNN_RING * n_embd * 4, "dspark frnn");

    // Allocate scratch activation buffer
    size_t off = 0;
    auto take = [&](size_t bytes) { size_t o = off; off += align256(bytes); return o; };
    const size_t T = engine::MAX_T;
    size_t o_mix16 = take(3 * T * n_embd * 2);
    size_t o_mixq = take(3 * T * blob(n_embd));
    size_t o_kv_tmp = take(T * 2048 * 4);
    size_t o_x = take(BLOCK * n_embd * 4);
    size_t o_tmp = take(BLOCK * n_embd * 4);
    size_t o_xq = take(BLOCK * blob(n_embd));
    size_t o_qkv = take(BLOCK * 5120 * 4);
    size_t o_part = take((size_t) BLOCK * n_head * NSPLIT_MAX * 130 * 4);
    size_t o_attnq = take(BLOCK * blob(3072));
    size_t o_gu = take(BLOCK * 18432 * 4);
    size_t o_actq = take(BLOCK * blob(9216));
    size_t o_hid_f32 = take(BLOCK * n_embd * 4);
    size_t o_hid_q = take(BLOCK * blob(n_embd));
    size_t o_base_logits = take((size_t) MAX_DRAFT * n_vocab * 4);
    size_t o_static = take((size_t) MAX_DRAFT * 768 * 4);
    size_t o_rnn_state = take(256 * 4);
    size_t o_prev = take(4);
    size_t o_latent_q8 = take(blob(256));
    size_t o_logits = take((size_t) n_vocab * 4);
    size_t o_wg_max_v = take(256 * 4);
    size_t o_wg_max_i = take(256 * 4);
    size_t o_cand_v = take(1024 * 4);
    size_t o_cand_i = take(1024 * 4);
    size_t o_cand_cnt = take(4);

    act_buf = vk.alloc(off, "dspark act");
    const uint64_t ba = act_buf.addr;
    b_mix16 = ba + o_mix16; b_mixq = ba + o_mixq; b_kv_tmp = ba + o_kv_tmp;
    b_x = ba + o_x; b_tmp = ba + o_tmp; b_xq = ba + o_xq; b_qkv = ba + o_qkv;
    b_part = ba + o_part; b_attnq = ba + o_attnq; b_gu = ba + o_gu; b_actq = ba + o_actq;
    b_hid_f32 = ba + o_hid_f32; b_hid_q = ba + o_hid_q; b_base_logits = ba + o_base_logits;
    b_static = ba + o_static; b_rnn_state = ba + o_rnn_state; b_prev = ba + o_prev;
    b_latent_q8 = ba + o_latent_q8; b_logits = ba + o_logits;
    b_wg_max_v = ba + o_wg_max_v; b_wg_max_i = ba + o_wg_max_i;
    b_cand_v = ba + o_cand_v; b_cand_i = ba + o_cand_i; b_cand_cnt = ba + o_cand_cnt;
    h_x = (float *) (act_buf.host + o_x);
    h_prev = (uint32_t *) (act_buf.host + o_prev);

    // Host-cached tiny output buffer for drafted tokens & draw distributions
    const size_t o_toks = 0;
    const size_t o_draws = align256(BLOCK * 4);
    out_buf = vk.alloc(o_draws + align256(BLOCK * sizeof(dspark_draw)), "dspark out", /*host_read=*/true);
    b_out_toks = out_buf.addr + o_toks;
    b_out_draws = out_buf.addr + o_draws;
    h_out_toks = (uint32_t *) (out_buf.host + o_toks);
    h_out_draws = (dspark_draw *) (out_buf.host + o_draws);

    // Enable target engine tap capture and fold W_fold / b_fold on GPU
    E.enable_taps();
    fold_output_proj(t_ho_w, t_ho_b);

    if (verbose) {
        fprintf(stderr, "dspark: %d layers, weights %.0f MiB, kv %.0f MiB, act %.0f MiB, ready in %.2f s\n",
                n_layer, w_used / 1048576.0, kv_total / 1048576.0, act_buf.size / 1048576.0, now_s() - t0);
    }
}

dspark::~dspark() {
    vk.free(weights_buf);
    for (auto & b : kv_bufs) vk.free(b);
    vk.free(frnn_buf);
    for (auto & b : saved) vk.free(b);
    vk.free(act_buf);
    vk.free(out_buf);
}

size_t dspark::state_bytes() const {
    size_t n = frnn_buf.size;
    for (int l = 0; l < n_layer; ++l) if (layers[l].is_swa) n += kv_bufs[l].size;
    return n;
}

void dspark::copy_state(int slot, bool save) {
    if (save) {
        if ((int) saved.size() <= slot) saved.resize(slot + 1);
        if (!saved[slot].buf) saved[slot] = vk.alloc(state_bytes(), "dspark checkpoint");
    } else if (slot >= (int) saved.size() || !saved[slot].buf) {
        die("dspark: load_state: empty slot %d", slot);
    }
    VkCommandBuffer cb = vk.begin();
    auto cp = [&](VkBuffer a, VkBuffer b, VkDeviceSize off_dst, VkDeviceSize sz) {
        VkBufferCopy r{save ? 0 : off_dst, save ? off_dst : 0, sz};
        vkCmdCopyBuffer(cb, save ? a : b, save ? b : a, 1, &r);
    };
    VkDeviceSize off = 0;
    cp(frnn_buf.buf, saved[slot].buf, off, frnn_buf.size);
    off += frnn_buf.size;
    for (int l = 0; l < n_layer; ++l) {
        if (!layers[l].is_swa) continue;
        cp(kv_bufs[l].buf, saved[slot].buf, off, kv_bufs[l].size);
        off += kv_bufs[l].size;
    }
    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);
}

void dspark::save_state(int slot) { copy_state(slot, true); }
void dspark::load_state(int slot) { copy_state(slot, false); }

void dspark::inject(uint64_t taps_addr, uint32_t tap_stride, int pos0, int n) {
    if (n <= 0) return;
    if (n > engine::MAX_T) die("dspark::inject: n=%d > MAX_T", n);
    const double t0 = now_s();
    const bool use_xmx = (n > engine::NT) && vk.has_coopmat;

    VkCommandBuffer cb = vk.begin();

    // 1. DFlare 4-tap mixing + RMSNorm for all 3 draft layers + f_rnn ring
    mix_push mp{};
    mp.TAPS = taps_addr;
    mp.ALPHA = b_alpha;
    for (int l = 0; l < 3; ++l) mp.NW[l] = layers[l].dflare_norm;
    mp.NW[3] = b_dspark_norm;
    mp.OUTQ = use_xmx ? 0 : b_mixq;
    mp.OUT16 = use_xmx ? b_mix16 : 0;
    mp.FRNN = frnn_buf.addr;
    mp.tap_stride = tap_stride;
    mp.ntok = (uint32_t) n;
    mp.pos0 = (uint32_t) pos0;
    mp.frnn_ring = (uint32_t) FRNN_RING;
    dispatch(cb, E.pipe("dspark_mix", 0, 16), &mp, sizeof(mp), (uint32_t) n, 4);

    // 2. For each draft layer, project K_ctx/V_ctx and write normed+RoPE K_ctx and V_ctx into KV cache
    for (int l = 0; l < n_layer; ++l) {
        const auto & L = layers[l];
        if (use_xmx) {
            const uint64_t x16 = b_mix16 + (uint64_t) l * n * n_embd * 2;
            xmx_run(cb, L.kv_ctx, x16, (uint32_t) n_embd, 2048, b_kv_tmp, 2048, n);
        } else {
            const uint64_t xq = b_mixq + (uint64_t) l * n * blob(n_embd);
            mvq_run(cb, L.kv_ctx, xq, blob(n_embd), b_kv_tmp, 2048, 2048, n);
        }
        kv_store_push kp{};
        kp.KV = b_kv_tmp;
        kp.KNORM = L.k_ctx_norm;
        kp.KC = k_cache[l];
        kp.VC = v_cache[l];
        kp.pos0 = (uint32_t) pos0;
        kp.cells = cells[l];
        kp.rope_theta = rope_theta;
        dispatch(cb, E.pipe("dspark_kv_store", 0, 16), &kp, sizeof(kp), (uint32_t) n, (uint32_t) n_head_kv);
    }

    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);
    timing.inject_s += now_s() - t0;
    timing.inject_calls++;
}

void dspark::draft(int32_t anchor, int pos0, int n_draft, float temp, const float * uniforms,
                   std::vector<int32_t> & out_toks, std::vector<dspark_draw> * out_draws) {
    if (n_draft < 1 || n_draft > MAX_DRAFT) die("dspark::draft: n_draft=%d out of range [1..%d]", n_draft, MAX_DRAFT);
    const double t0 = now_s();

    // Populate block input on host: slot 0 = embed(anchor), slots 1..7 = mask_embd
    M.embed(anchor, h_x);
    for (int s = 1; s < BLOCK; ++s) memcpy(h_x + (size_t) s * n_embd, mask_embd.data(), (size_t) n_embd * 4);
    *h_prev = (uint32_t) anchor;

    VkCommandBuffer cb = vk.begin();

    // 1. 3-layer bidirectional block transformer (full trained block B = 8)
    for (int l = 0; l < n_layer; ++l) {
        const auto & L = layers[l];

        // Pre-attention norm (fuses previous layer's FFN residual add for l > 0)
        elem_norm_push np0{b_x, l == 0 ? 0ul : b_tmp, L.attn_norm, 0ul, b_xq, 0u, 0u};
        dispatch(cb, E.pipe("dspark_elem_norm", 0, 16), &np0, sizeof(np0), BLOCK);

        // QKV projection [8][5120]
        mvq_run(cb, L.qkv, b_xq, blob(n_embd), b_qkv, 5120, 5120, BLOCK);

        // Per-head Q/K RMSNorm + NeoX RoPE in-place
        qk_rope_push rp{b_qkv, L.q_norm, L.k_norm, (uint32_t) pos0, rope_theta};
        dispatch(cb, E.pipe("dspark_qk_rope", 0, 16), &rp, sizeof(rp), BLOCK, (uint32_t) (n_head + n_head_kv));

        // Split-K bidirectional attention over context [lo, pos0) + block [0..7]
        const uint32_t window = L.is_swa ? (uint32_t) swa_window : 0u;
        const uint32_t lo = (window && (uint32_t) pos0 > window) ? ((uint32_t) pos0 - window) : 0u;
        const uint32_t nctx = (uint32_t) pos0 - lo;
        const uint32_t nsplit = std::min<uint32_t>(NSPLIT_MAX, std::max<uint32_t>(1u, (nctx + 127u) / 128u));

        attn_push ap{};
        ap.QKV = b_qkv; ap.KC = k_cache[l]; ap.VC = v_cache[l]; ap.PART = b_part;
        ap.pos0 = (uint32_t) pos0; ap.cells = cells[l]; ap.window = window; ap.nsplit = nsplit;
        ap.scale = 1.0f / sqrtf((float) head_dim);
        dispatch(cb, E.pipe("dspark_attn", 0, 16), &ap, sizeof(ap), (uint32_t) n_head_kv, nsplit);

        // Combine splits + quantize to q8_1
        comb_push cp{b_part, b_attnq, nsplit, 0u};
        dispatch(cb, E.pipe("dspark_attn_combine", 0, 32), &cp, sizeof(cp), (uint32_t) n_head, BLOCK);

        // Attention output projection -> b_tmp
        mvq_run(cb, L.wo, b_attnq, blob(3072), b_tmp, (uint32_t) n_embd, (uint32_t) n_embd, BLOCK);

        // Residual add (X += b_tmp) + FFN norm -> b_xq
        elem_norm_push np1{b_x, b_tmp, L.ffn_norm, 0ul, b_xq, 0u, 0u};
        dispatch(cb, E.pipe("dspark_elem_norm", 0, 16), &np1, sizeof(np1), BLOCK);

        // FFN gate+up -> SwiGLU (q8_1) -> FFN down -> b_tmp
        mvq_run(cb, L.gate_up, b_xq, blob(n_embd), b_gu, 18432, 18432, BLOCK);
        elem_swiglu_push sp{b_gu, b_actq};
        dispatch(cb, E.pipe("dspark_elem_swiglu", 0, 32), &sp, sizeof(sp), 36, BLOCK);
        mvq_run(cb, L.down, b_actq, blob(9216), b_tmp, (uint32_t) n_embd, (uint32_t) n_embd, BLOCK);
    }

    // 2. Final residual add + output_norm on draft slots [1..n_draft] -> b_hid_f32[0..n_draft-1], b_hid_q[0..n_draft-1]
    elem_norm_push npf{b_x, b_tmp, b_output_norm, b_hid_f32, b_hid_q, 1u, 0u};
    dispatch(cb, E.pipe("dspark_elem_norm", 0, 16), &npf, sizeof(npf), (uint32_t) n_draft);

    // 3. Base logits via target LM head (no softcap!) + Markov static context
    mvq_run(cb, M.output, b_hid_q, blob(n_embd), b_base_logits, (uint32_t) n_vocab, (uint32_t) n_vocab, n_draft);

    rnn_static_push rsp{};
    rsp.WRNN = b_wrnn; rsp.BIAS = b_brnn; rsp.HID = b_hid_f32; rsp.FRNN = frnn_buf.addr; rsp.STATIC = b_static;
    rsp.frnn_slot = pos0 > 0 ? (uint32_t) ((pos0 - 1) % FRNN_RING) : 0u;
    dispatch(cb, E.pipe("dspark_rnn_static", 0, 16), &rsp, sizeof(rsp), 768, (uint32_t) n_draft);

    // 4. Recurrent Markov head + GPU greedy or top-64 probabilistic sampling (all n_draft steps in 1 CB!)
    const float inv_temp = temp > 0.0f ? (1.0f / temp) : 0.0f;
    for (int s = 0; s < n_draft; ++s) {
        rnn_step_push stp{};
        stp.WRNN = b_wrnn; stp.W1 = b_w1; stp.STATIC = b_static; stp.STATE = b_rnn_state;
        stp.PREV = b_prev; stp.LATENT_Q8 = b_latent_q8; stp.step = (uint32_t) s;
        dispatch(cb, E.pipe("dspark_rnn_step", 0, 32), &stp, sizeof(stp), 1);

        markov_p0_push p0{};
        p0.WQ = b_wfold_q; p0.WS = b_wfold_s; p0.BFOLD = b_bfold;
        p0.BASE = b_base_logits + (uint64_t) s * n_vocab * 4;
        p0.LATENT_Q8 = b_latent_q8; p0.LOGITS = b_logits;
        p0.WG_MAX_V = b_wg_max_v; p0.WG_MAX_I = b_wg_max_i;
        p0.n_vocab = (uint32_t) n_vocab; p0.softcap = softcap; p0.inv_temp = inv_temp;
        dispatch(cb, E.pipe("dspark_markov_p0", 0, 16), &p0, sizeof(p0), 256);

        markov_p1_push p1{};
        p1.WG_MAX_V = b_wg_max_v; p1.WG_MAX_I = b_wg_max_i; p1.PREV = b_prev; p1.OUT_TOKS = b_out_toks;
        p1.CAND_V = b_cand_v; p1.CAND_I = b_cand_i; p1.CAND_CNT = b_cand_cnt;
        p1.step = (uint32_t) s; p1.inv_temp = inv_temp;
        dispatch(cb, E.pipe("dspark_markov_p1", 0, 16), &p1, sizeof(p1), 1);

        if (inv_temp > 0.0f) {
            markov_p2_push p2{b_logits, b_cand_v, b_cand_i, b_cand_cnt, (uint32_t) n_vocab, inv_temp};
            dispatch(cb, E.pipe("dspark_markov_p2", 0, 16), &p2, sizeof(p2), 64);

            markov_p3_push p3{};
            p3.CAND_V = b_cand_v; p3.CAND_I = b_cand_i; p3.CAND_CNT = b_cand_cnt;
            p3.PREV = b_prev; p3.OUT_TOKS = b_out_toks; p3.OUT_DRAWS = b_out_draws;
            p3.step = (uint32_t) s; p3.inv_temp = inv_temp; p3.uniform_u = uniforms ? uniforms[s] : 0.5f;
            dispatch(cb, E.pipe("dspark_markov_p3", 0, 16), &p3, sizeof(p3), 1);
        }
    }

    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);

    out_toks.resize(n_draft);
    for (int s = 0; s < n_draft; ++s) out_toks[s] = (int32_t) h_out_toks[s];
    if (out_draws) {
        out_draws->resize(n_draft);
        if (inv_temp > 0.0f) {
            memcpy(out_draws->data(), h_out_draws, (size_t) n_draft * sizeof(dspark_draw));
        }
    }

    timing.draft_s += now_s() - t0;
    timing.draft_calls++;
}
