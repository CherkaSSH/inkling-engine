#include "model.h"
#include "iq1s_grid.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>

static constexpr size_t CHUNK_BYTES = size_t(2) << 30;   // 2 GiB buffers (maxBufferSize is 4 GiB)

// ---- CPU dequantization (embedding lookup only) -------------------------------------------------
static void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void dequant_row(uint32_t type, const uint8_t * src, float * y, int64_t k) {
    switch (type) {
        case T_F32: memcpy(y, src, k * 4); return;
        case T_F16: for (int64_t i = 0; i < k; ++i) y[i] = fp16_to_f32(((const uint16_t *) src)[i]); return;
        case T_Q8_0:
            for (int64_t b = 0; b < k / 32; ++b) {
                const uint8_t * blk = src + b * 34;
                float d = fp16_to_f32(*(const uint16_t *) blk);
                for (int i = 0; i < 32; ++i) y[b * 32 + i] = d * (int8_t) blk[2 + i];
            }
            return;
        case T_Q4_K:
            for (int64_t b = 0; b < k / 256; ++b) {
                const uint8_t * blk = src + b * 144;
                float d = fp16_to_f32(*(const uint16_t *) blk), dmin = fp16_to_f32(*(const uint16_t *) (blk + 2));
                const uint8_t * sc = blk + 4, * q = blk + 16;
                float * o = y + b * 256;
                for (int j = 0, is = 0; j < 256; j += 64, is += 2) {
                    uint8_t s0, m0, s1, m1;
                    get_scale_min_k4(is, sc, s0, m0);
                    get_scale_min_k4(is + 1, sc, s1, m1);
                    for (int l = 0; l < 32; ++l) o[j + l] = d * s0 * (q[l] & 0xF) - dmin * m0;
                    for (int l = 0; l < 32; ++l) o[j + 32 + l] = d * s1 * (q[l] >> 4) - dmin * m1;
                    q += 32;
                }
            }
            return;
        case T_Q6_K:
            for (int64_t b = 0; b < k / 256; ++b) {
                const uint8_t * blk = src + b * 210;
                const uint8_t * ql = blk, * qh = blk + 128;
                const int8_t * sc = (const int8_t *) (blk + 192);
                float d = fp16_to_f32(*(const uint16_t *) (blk + 208));
                float * o = y + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        o[l] = d * sc[is] * ((int) ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32);
                        o[l + 32] = d * sc[is + 2] * ((int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        o[l + 64] = d * sc[is + 4] * ((int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                        o[l + 96] = d * sc[is + 6] * ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
                    o += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
    }
    die("embedding type %s not supported on CPU", qtype(type).name);
}

// ---- parallel helper ----------------------------------------------------------------------------
template <class F> static void parallel_rows(int64_t n, F && f) {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int nt = (int) std::min<int64_t>(hw, std::max<int64_t>(1, n / 64));
    if (nt == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        int64_t a = n * i / nt, b = n * (i + 1) / nt;
        th.emplace_back([&, a, b] { f(a, b); });
    }
    for (auto & t : th) t.join();
}

model::alloc_t model::gpu_alloc(size_t bytes) {
    bytes = (bytes + 255) & ~size_t(255);
    if (bytes > CHUNK_BYTES) die("tensor of %zu bytes exceeds chunk size", bytes);
    if (chunks.empty() || chunks.back().used + bytes > chunks.back().buf.size) {
        chunks.push_back({vk.alloc(CHUNK_BYTES, "weights"), 0});
    }
    auto & c = chunks.back();
    alloc_t a{c.buf.addr + c.used, c.buf.host + c.used};
    c.used += bytes;
    gpu_bytes += bytes;
    return a;
}

uint64_t model::upload_f32(const gguf_tensor & t) {
    if (t.type != T_F32) die("%s: expected f32", t.name.c_str());
    auto a = gpu_alloc(t.nbytes);
    memcpy(a.host, t.data, t.nbytes);
    return a.addr;
}

static float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }

static inline int round_clamp(float v, int hi) {
    if (v <= 0.0f) return 0;
    const int i = (int) (v + 0.5f);
    return i > hi ? hi : i;
}

// Weighted least-squares 4-bit asymmetric quantizer for one 32-element sub-block (matches llama.cpp make_qkx2_quants).
static float make_q4_subblock(const float * x, float & min_out) {
    float xmin = x[0], xmax = x[0], sum_w = 0.0f, sum_x = 0.0f, sum_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        xmin = std::min(xmin, x[i]);
        xmax = std::max(xmax, x[i]);
        sum_x2 += x[i] * x[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax == xmin) { min_out = 0.0f; return 0.0f; }

    const float av_x = sqrtf(sum_x2 * (1.0f / 32.0f));
    float w[32];
    for (int i = 0; i < 32; ++i) {
        w[i] = av_x + fabsf(x[i]);
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }

    const float inv_range = 1.0f / (xmax - xmin);
    float best_scale = (xmax - xmin) * (1.0f / 15.0f), best_min = xmin, best_mad = 1e30f;
    for (int step = -4; step <= 4; ++step) {
        const float is = (15.0f + 0.2f * step) * inv_range;
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        uint8_t L[32];
        for (int i = 0; i < 32; ++i) {
            const int l = round_clamp(is * (x[i] - xmin), 15);
            L[i] = (uint8_t) l;
            const float wl = w[i] * (float) l;
            sum_l += wl;
            sum_l2 += wl * (float) l;
            sum_xl += wl * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0.0f) continue;
        float sc = (sum_w * sum_xl - sum_x * sum_l) / D;
        float mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (mn > 0.0f) {
            mn = 0.0f;
            sc = sum_xl / sum_l2;
        }
        if (sc <= 0.0f) continue;
        float mad = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float diff = sc * (float) L[i] + mn - x[i];
            mad += w[i] * diff * diff;
        }
        if (mad < best_mad) {
            best_mad = mad;
            best_scale = sc;
            best_min = mn;
        }
    }
    min_out = -best_min;
    return best_scale;
}

static void quantize_q8_0_to_q4_k_row(const uint8_t * src_q8, uint8_t * dst_q4k, int64_t K) {
    float x[256];
    for (int64_t b = 0; b < K / 256; ++b) {
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t * blk = src_q8 + (b * 8 + sb) * 34;
            const float d8 = fp16_to_f32(*(const uint16_t *) blk);
            for (int i = 0; i < 32; ++i) x[sb * 32 + i] = d8 * (int8_t) blk[2 + i];
        }
        float scales[8], mins[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int sb = 0; sb < 8; ++sb) {
            scales[sb] = make_q4_subblock(x + sb * 32, mins[sb]);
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
            ls[sb] = (uint8_t) round_clamp(scales[sb] * inv_d, 63);
            lm[sb] = (uint8_t) round_clamp(mins[sb] * inv_dm, 63);
        }

        uint8_t * out = dst_q4k + b * 144;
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
                const uint8_t q0 = (uint8_t) round_clamp((x0[l] + mn0) * is0, 15);
                const uint8_t q1 = (uint8_t) round_clamp((x1[l] + mn1) * is1, 15);
                q[l] = (uint8_t) (q0 | (q1 << 4));
            }
        }
    }
}

gpu_mat model::upload_mat(const std::vector<const gguf_tensor *> & parts, bool force_f16, bool force_q4k) {
    const gguf_tensor & p0 = *parts[0];
    gpu_mat m;
    m.K = (uint32_t) p0.ne[0];
    const int64_t E = p0.ne[2];
    int64_t M = 0;
    for (auto * p : parts) {
        if (p->ne[0] != p0.ne[0] || p->type != p0.type || p->ne[2] != E) die("mat group mismatch at %s", p->name.c_str());
        M += p->ne[1];
    }
    if (E > 1 && parts.size() > 1) die("cannot concatenate expert tensors");
    m.M = (uint32_t) M;
    uint32_t type = p0.type;
    if (type == T_F32 || type == T_BF16 || force_f16) {
        if (type != T_F32 && type != T_F16 && type != T_BF16) die("%s: cannot convert %s to f16", p0.name.c_str(), qtype(type).name);
        m.type = T_F16;
        m.blk_row = m.K / 16;
        m.es_q = (uint64_t) M * m.K * 2;
        auto a = gpu_alloc(m.es_q * E);
        m.q = a.addr;
        int64_t row0 = 0;
        for (auto * p : parts) {
            const int64_t rows = p->ne[1] * E;
            parallel_rows(rows, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    uint16_t * dst = (uint16_t *) (a.host + ((row0 + r) * m.K) * 2);
                    if (p->type == T_F32) { const float * s = (const float *) p->data + r * m.K; for (uint32_t i = 0; i < m.K; ++i) dst[i] = f32_to_fp16(s[i]); }
                    else if (p->type == T_BF16) { const uint16_t * s = (const uint16_t *) p->data + r * m.K; for (uint32_t i = 0; i < m.K; ++i) dst[i] = f32_to_fp16(bf16_to_f32(s[i])); }
                    else memcpy(dst, (const uint16_t *) p->data + r * m.K, m.K * 2);
                }
            });
            row0 += p->ne[1];
        }
        return m;
    }

    if (force_q4k && type == T_Q8_0 && (m.K % 256) == 0) {
        m.type = T_Q4_K;
        m.blk_row = m.K / 256;
        const int64_t nb = m.blk_row;
        m.es_q = (uint64_t) M * nb * 144;
        auto aq = gpu_alloc(m.es_q * E);
        m.q = aq.addr;
        int64_t row0 = 0;
        for (auto * p : parts) {
            const int64_t rows = p->ne[1];
            const size_t src_row = row_bytes(T_Q8_0, p->ne[0]);
            parallel_rows(rows * E, [&](int64_t r0, int64_t r1) {
                for (int64_t rr = r0; rr < r1; ++rr) {
                    const int64_t e = rr / rows, r = rr % rows;
                    const uint8_t * src = p->data + rr * src_row;
                    uint8_t * dst = aq.host + (e * M + row0 + r) * nb * 144;
                    quantize_q8_0_to_q4_k_row(src, dst, m.K);
                }
            });
            row0 += rows;
        }
        return m;
    }

    m.type = type;
    const auto & qi = qtype(type);
    m.blk_row = m.K / qi.block_elems;
    const int64_t nb = m.blk_row;
    // per-block plane sizes: q (quants), s (f16 scale), h (high bits); 0 = unused
    size_t bq = 0, bs = 0, bh = 0;
    switch (type) {
        case T_Q4_K: bq = 144; break;
        case T_Q6_K: bq = 212; break;
        case T_Q8_0: bq = 32; bs = 2; break;
        case T_Q5_0: bq = 16; bs = 2; bh = 4; break;
        case T_Q2_0: bq = 16; bs = 2; break;
        case T_IQ1_S: bq = 32; bs = 2; bh = 16; break;
        default: die("%s: weight type %s not supported", p0.name.c_str(), qi.name);
    }
    m.es_q = M * nb * bq; m.es_s = M * nb * bs; m.es_h = M * nb * bh;
    auto aq = gpu_alloc(m.es_q * E);
    m.q = aq.addr;
    alloc_t as{0, nullptr}, ah{0, nullptr};
    if (bs) { as = gpu_alloc(m.es_s * E); m.s = as.addr; }
    if (bh) { ah = gpu_alloc(m.es_h * E); m.h = ah.addr; }

    int64_t row0 = 0;
    for (auto * p : parts) {
        const int64_t rows = p->ne[1];
        const size_t src_row = row_bytes(type, p->ne[0]);
        parallel_rows(rows * E, [&](int64_t r0, int64_t r1) {
            for (int64_t rr = r0; rr < r1; ++rr) {
                const int64_t e = rr / rows, r = rr % rows;
                const uint8_t * src = p->data + rr * src_row;
                const int64_t g0 = (e * M + row0 + r) * nb;   // destination block index
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t * blk = src + b * qi.block_bytes;
                    const int64_t g = g0 + b;
                    switch (type) {
                        case T_Q4_K: memcpy(aq.host + g * 144, blk, 144); break;
                        case T_Q6_K: memcpy(aq.host + g * 212, blk, 210); memset(aq.host + g * 212 + 210, 0, 2); break;
                        case T_Q8_0: memcpy(as.host + g * 2, blk, 2); memcpy(aq.host + g * 32, blk + 2, 32); break;
                        case T_Q5_0: memcpy(as.host + g * 2, blk, 2); memcpy(ah.host + g * 4, blk + 2, 4); memcpy(aq.host + g * 16, blk + 6, 16); break;
                        case T_Q2_0: {
                            // per 16 elements (one u32): element 4k+b moves to byte b, bits 2k..2k+1, so that
                            // (w >> 2k) & 0x03030303 yields elements 4k..4k+3 (shaders/quantq.glsl)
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

model::model(const std::string & path, vk_context & vk_, bool verbose, bool requant_attn) : vk(vk_) {
    const double t0 = now_s();
    file = std::make_unique<gguf_file>(path);
    const gguf_file & f = *file;
    const std::string arch = f.get_str("general.architecture");
    if (arch != "inkling2_loop" && arch != "inkling2") die("unsupported architecture %s", arch.c_str());
    madvise(f.map, f.map_size, MADV_SEQUENTIAL);
    auto key = [&](const char * k) { return arch + "." + k; };

    hp.n_layer = (int) f.get_int(key("block_count"));
    hp.n_embd = (int) f.get_int(key("embedding_length"));
    auto first = [&](const char * k) {
        auto it = f.kv.find(key(k));
        if (it == f.kv.end()) die("missing %s", k);
        if (auto * v = std::get_if<int64_t>(&it->second)) return (int) *v;
        const auto & a = std::get<std::vector<int64_t>>(it->second);
        for (auto x : a) if (x != a[0]) die("%s varies per layer: unsupported", k);
        return (int) a[0];
    };
    hp.n_head = first("attention.head_count");
    hp.n_head_kv = first("attention.head_count_kv");
    hp.head_dim = (int) f.get_int(key("attention.key_length"));
    hp.n_expert = (int) f.get_int(key("expert_count"));
    hp.n_expert_used = (int) f.get_int(key("expert_used_count"));
    hp.n_ff_exp = first("expert_feed_forward_length");
    hp.n_vocab = (int) f.get_int(key("vocab_size_unpadded"));
    hp.n_vocab_padded = (int) f.get_int(key("vocab_size"));
    hp.n_swa = (int) f.get_int(key("attention.sliding_window"));
    hp.n_rel = (int) f.get_int(key("attention.relative_length"));
    hp.n_rel_extent = (int) f.get_int(key("attention.relative_extent"));
    hp.n_conv = (int) f.get_int(key("shortconv.l_cache"));
    hp.block_size = (int) f.get_int(key("attn_res.block_size"));
    hp.eps = (float) f.get_float(key("attention.layer_norm_rms_epsilon"));
    hp.qk_clip = (float) f.get_float(key("attention.qk_clip"));
    hp.rel_clip = (float) f.get_float(key("attention.relative_clip"));
    hp.log_alpha = (float) f.get_float(key("attention.log_scale_alpha"));
    hp.log_floor = (float) f.get_float(key("attention.log_scale_floor"));
    hp.situ_beta = (float) f.get_float(key("activation.situ_beta"));
    hp.situ_lb = (float) f.get_float(key("activation.situ_linear_beta"));
    hp.expert_scale = (float) f.get_float(key("expert_weights_scale"), 1.0);
    hp.softcap = (float) f.get_float(key("final_logit_softcapping"), 0.0);
    hp.is_swa = f.get_bool_arr(key("attention.sliding_window_pattern"));
    if (arch == "inkling2_loop") {
        hp.loop_start = (int) f.get_int(key("loop.start"));
        hp.loop_end = (int) f.get_int(key("loop.end"));
        hp.n_passes = (int) f.get_int(key("loop.count"));
        hp.gate_rank = (int) f.get_int(key("loop.gate_rank"));
        if (f.get_bool(key("loop.varying"), false)) die("varying loops unsupported");
    }
    if (hp.n_embd != 2304 || hp.n_head != 24 || hp.n_head_kv != 8 || hp.head_dim != 128 || hp.n_rel != 16 ||
        hp.n_conv != 4 || hp.n_expert_used != 8 || hp.n_expert != 128 || hp.n_swa != 1024 || hp.n_rel_extent != 1024 ||
        (hp.gate_rank && hp.gate_rank != 64)) {
        die("model dimensions differ from the Inkling 2 Mini shapes the kernels are specialised for");
    }

    // tables: pack IQ1_S grid (2048 x 8 trits in {-1,0,1}) to 2 bits/trit = 4 KB so workgroups can stage it in SLM
    {
        auto a = gpu_alloc(2048 * 2);
        uint16_t * dst = (uint16_t *) a.host;
        for (int i = 0; i < 2048; ++i) {
            const uint64_t g = k_iq1s_grid[i];
            uint16_t p = 0;
            for (int k = 0; k < 8; ++k) {
                const int8_t v = (int8_t) ((g >> (8 * k)) & 0xFF);
                p |= uint16_t((v + 1) & 3) << (2 * k);
            }
            dst[i] = p;
        }
        iq1s_grid = a.addr;
    }

    tok_embd = &f.tensor("token_embd.weight");
    {
        const auto & tn = f.tensor("token_embd_norm.weight");
        tok_norm.assign((const float *) tn.data, (const float *) tn.data + hp.n_embd);
    }
    output = upload_mat({&f.tensor("output.weight")});
    output_norm = upload_f32(f.tensor("output_norm.weight"));
    output_res_query = upload_f32(f.tensor("output_res_query.weight"));

    layers.resize(hp.n_layer);
    for (int il = 0; il < hp.n_layer; ++il) {
        auto & L = layers[il];
        auto T = [&](const char * n) -> const gguf_tensor & { return f.tensor("blk." + std::to_string(il) + "." + n); };
        auto TF = [&](const char * n) { return f.find("blk." + std::to_string(il) + "." + n); };
        const bool swa = hp.is_swa[il];

        // attention input projections, canonical order Q R S G | K KP | V VP, grouped by type
        struct part { const gguf_tensor * t; uint32_t off; int seg; };
        std::vector<part> ps = {{&T("attn_q.weight"), 0, 0}, {&T("attn_rel.weight"), 3072, 0},
                                {&T("attn_sink_proj.weight"), 3456, 0}, {&T("attn_gate.weight"), 3480, 0},
                                {&T("attn_k.weight"), 6552, 1}};
        if (!swa) ps.push_back({&T("attn_k_conv_proj.weight"), 7576, 1});
        ps.push_back({&T("attn_v.weight"), 7608, 2});
        if (!swa) ps.push_back({&T("attn_v_conv_proj.weight"), 8632, 2});
        // split into runs of identical type that are contiguous in the canonical layout
        size_t i = 0;
        while (i < ps.size()) {
            size_t j = i + 1;
            uint32_t end_off = ps[i].off + (uint32_t) ps[i].t->ne[1];
            while (j < ps.size() && ps[j].t->type == ps[i].t->type && ps[j].off == end_off) {
                end_off += (uint32_t) ps[j].t->ne[1];
                ++j;
            }
            mat_group g;
            std::vector<const gguf_tensor *> ts;
            uint32_t row = 0;
            g.b1 = g.b2 = UINT32_MAX;
            for (size_t k = i; k < j; ++k) {
                if (ps[k].seg >= 1 && g.b1 == UINT32_MAX) g.b1 = row;
                if (ps[k].seg >= 2 && g.b2 == UINT32_MAX) g.b2 = row;
                ts.push_back(ps[k].t);
                row += (uint32_t) ps[k].t->ne[1];
            }
            if (g.b2 == UINT32_MAX) g.b2 = row;
            if (g.b1 == UINT32_MAX) g.b1 = g.b2;
            g.yoff = ps[i].off;
            g.w = upload_mat(ts, false, requant_attn);
            L.attn_in.push_back(g);
            i = j;
        }
        L.wo = upload_mat({&T("attn_output.weight")}, false, requant_attn);
        L.q_clip = upload_f32(T("attn_q_clip.weight"));
        L.rel_clip = upload_f32(T("attn_rel_clip.weight"));
        L.rel_bias = upload_f32(T("attn_rel_bias.weight"));
        L.k_conv = upload_f32(T("attn_k_conv.weight"));
        L.v_conv = upload_f32(T("attn_v_conv.weight"));
        L.attn_post_conv = upload_f32(T("attn_post_conv.weight"));
        L.ffn_post_conv = upload_f32(T("ffn_post_conv.weight"));
        if (swa) {
            L.attn_norm = upload_f32(T("attn_norm.weight"));
        } else {
            L.q_norm = upload_f32(T("attn_q_inp_norm.weight"));
            L.k_norm = upload_f32(T("attn_k_inp_norm.weight"));
            L.v_norm = upload_f32(T("attn_v_inp_norm.weight"));
        }
        if (auto * rq = TF("attn_res_query.weight")) {
            L.attn_res_query = upload_f32(*rq);
            L.attn_res_nq = (int) rq->ne[1];
        }
        L.ffn_res_query = upload_f32(T("ffn_res_query.weight"));
        L.ffn_norm = upload_f32(T("ffn_norm.weight"));
        {   // the reference runs the router in f32 (expert_router_f32): f16 weights flip near-tied expert choices
            const auto & t = T("ffn_gate_inp.weight");
            if (t.type != T_F32) die("router weights are %s, expected f32", qtype(t.type).name);
            L.router.type = T_F32;
            L.router.K = (uint32_t) t.ne[0];
            L.router.M = (uint32_t) t.ne[1];
            L.router.blk_row = L.router.K / 16;
            L.router.q = upload_f32(t);
        }
        if (auto * pb = TF("exp_probs_b.bias")) L.probs_b = upload_f32(*pb);
        else {
            auto a = gpu_alloc(hp.n_expert * 4);
            memset(a.host, 0, hp.n_expert * 4);
            L.probs_b = a.addr;
        }
        L.gate_up = upload_mat({&T("ffn_gate_up_exps.weight")});
        L.down = upload_mat({&T("ffn_down_exps.weight")});

        if (il >= hp.loop_start && il < hp.loop_end && hp.n_passes > 1) {
            L.msg_query = upload_f32(T("loop_msg_query.weight"));
            // controllers q, k, v, ffn: down[rank][2n], gain[n][rank], forget[n][rank] as f16, contiguous
            const char * names[4] = {"q", "k", "v", "ffn"};
            const size_t n = hp.n_embd, r = hp.gate_rank;
            const size_t per = r * 2 * n + 2 * n * r;
            auto a = gpu_alloc(per * 4 * 2);
            L.ctrl = a.addr;
            uint16_t * dst = (uint16_t *) a.host;
            for (int c = 0; c < 4; ++c) {
                const std::string base = std::string("loop_") + names[c] + "_ctrl_";
                const gguf_tensor * ws[3] = {&T((base + "down.weight").c_str()), &T((base + "gain.weight").c_str()),
                                             &T((base + "forget.weight").c_str())};
                size_t off = 0;
                for (auto * w : ws) {
                    std::vector<float> tmp(w->nelements());
                    for (int64_t row = 0; row < w->ne[1]; ++row)
                        dequant_row(w->type, w->data + row * row_bytes(w->type, w->ne[0]), tmp.data() + row * w->ne[0], w->ne[0]);
                    for (size_t k = 0; k < tmp.size(); ++k) dst[c * per + off + k] = f32_to_fp16(tmp[k]);
                    off += tmp.size();
                }
                if (off != per) die("loop controller size mismatch");
            }
        }
        if (verbose) fprintf(stderr, "\rloading: layer %d/%d, %.2f GiB", il + 1, hp.n_layer, gpu_bytes / 1073741824.0);
    }
    if (verbose) fprintf(stderr, "\n");
    // the weights now live in GPU memory: drop the rest of the file's page cache, but keep token_embd warm
    {
        const size_t pg = 4096;
        const size_t emb_off = (size_t) (tok_embd->data - f.map);
        const size_t emb_lo = emb_off & ~(pg - 1);
        const size_t emb_hi = std::min(f.map_size, (emb_off + tok_embd->nbytes + pg - 1) & ~(pg - 1));
        if (emb_lo > 0) {
            madvise(f.map, emb_lo, MADV_DONTNEED);
            posix_fadvise(f.fd, 0, (off_t) emb_lo, POSIX_FADV_DONTNEED);
        }
        if (emb_hi < f.map_size) {
            madvise(f.map + emb_hi, f.map_size - emb_hi, MADV_DONTNEED);
            posix_fadvise(f.fd, (off_t) emb_hi, (off_t) (f.map_size - emb_hi), POSIX_FADV_DONTNEED);
        }
        madvise(f.map + emb_lo, emb_hi - emb_lo, MADV_WILLNEED);
    }
    if (verbose) fprintf(stderr, "model: %s, %.2f GiB on GPU, loaded in %.1f s\n", f.get_str("general.name").c_str(),
                         gpu_bytes / 1073741824.0, now_s() - t0);
}

model::~model() {
    for (auto & c : chunks) vk.free(c.buf);
}

void model::embed(int32_t id, float * out) const {
    const size_t rb = row_bytes(tok_embd->type, tok_embd->ne[0]);
    dequant_row(tok_embd->type, tok_embd->data + (size_t) id * rb, out, hp.n_embd);
    double ss = 0;
    for (int i = 0; i < hp.n_embd; ++i) ss += (double) out[i] * out[i];
    const float inv = 1.0f / sqrtf((float) (ss / hp.n_embd) + hp.eps);
    for (int i = 0; i < hp.n_embd; ++i) out[i] = out[i] * inv * tok_norm[i];
}
