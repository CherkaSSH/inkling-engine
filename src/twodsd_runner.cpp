#include "twodsd_runner.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

struct ctrl_push {
    uint64_t W, CUR, MSG, G, OUT, INVC, INVM;
    uint32_t cur_cs, cur_ts, cbase, out_cs, out_ts, n, rank, invc_cs, invc_ts, ntok, pad1, pad2;
};

struct comb_push {
    uint64_t PART, QKV, OUT, OUTQ;
    uint32_t nsplit, pad;
};

struct router_mm_push {
    uint64_t W, X, Y;
    uint32_t K, M, blk_row, ntok, xstride;
};

struct topk_push {
    uint64_t LOGITS, BIAS, IDS, WTS;
    uint32_t n_expert;
    float scale;
};

struct router_push {
    uint64_t W, X, Y, BIAS, IDS, WTS, COUNTER;
    uint32_t K, M, blk_row, ntok, xstride, nwg;
    float scale, pad;
};

struct route_push {
    uint64_t IDS, CNT, OFF, LIST, TILES, IND;
    uint32_t n_entries, n_expert, n_gu_blk, n_dn_blk;
};

struct gu_push {
    uint64_t Wq, Ws, Wh, Wg, X, ACT, IDS, es_q, es_s, es_h, ESC, SLOT;
    uint32_t K, n_ff, blk_row, n_used;
    float beta, lb;
    uint32_t xstride, astride;
};

struct gumm_push {
    uint64_t Wq, Ws, Wh, Wg, X, ACT, CNT, OFF, LIST, TILES, es_q, es_s, es_h, ESC, SLOT;
    uint32_t K, n_ff, blk_row, n_used;
    float beta, lb;
    uint32_t xstride, astride;
};

struct guxmx_push {
    uint64_t Wq, Ws, Wh, Wg, X16, ACT16, CNT, OFF, LIST, TILES, es_q, es_s, es_h, ESC, SLOT;
    uint32_t K, n_ff, blk_row, n_used;
    float beta, lb;
    uint32_t xstride, astride;
};

struct dmm_push {
    uint64_t Wq, Ws, Wh, Wg, ACT, MO, CNT, OFF, LIST, TILES, es_q, es_s, es_h, ESC, SLOT;
    uint32_t K, M, blk_row, astride;
};

struct dnxmx_push {
    uint64_t Wq, Ws, Wh, Wg, ACT16, MO, CNT, OFF, LIST, TILES, es_q, es_s, es_h, ESC, SLOT;
    uint32_t K, M, blk_row, astride;
};

struct gather_scatter_push {
    uint64_t SRC, DST, IDX;
    uint32_t dim, n, src_stride, src_off, dst_stride, dst_off, pad0, pad1;
};

struct commit_push {
    uint64_t JOBS;
    uint32_t n_jobs, ring;
};

struct argmax_push {
    uint64_t LOGITS, OUT_IDS;
    uint32_t n_rows, n_vocab;
    float softcap;
    uint32_t pad0;
};

struct attn_prep_tree_push {
    uint64_t QKV, PLANES, META;
    uint64_t KCONV, VCONV, QCLIP, RCLIP;
    uint64_t QOUT, ROUT;
    uint32_t ntok, ring, full, pad0;
    float alpha, inv_floor, qk_clip, rel_clip;
};

struct attn_tree_push {
    uint64_t Q, R, QKV, PLANES, META, RELB, PART;
    uint32_t prefix_len, ntok, window, extent;
    uint32_t nsplit, pad0;
    float scale, pad1;
};

struct conv_res_tree_push {
    uint64_t MO, Y, RES, PLANES, META, CW, WTS;
    uint32_t M, n_used, ntok, ring;
    uint32_t chan_off, pad0, pad1, pad2;
};

static constexpr uint32_t QKV_STRIDE = 8664;
static constexpr uint32_t CONV_CH = 6656;
static constexpr uint32_t META_STRIDE = 80;
static constexpr uint32_t MV_WG = 64;
static constexpr uint32_t R_ROWS = 2;
static constexpr uint32_t blob(uint32_t K) { return K + K / 2; }
static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

static const char * tname(uint32_t t) {
    switch (t) {
        case T_Q4_K: return "Q4_K"; case T_Q6_K: return "Q6_K"; case T_Q8_0: return "Q8_0"; case T_Q5_0: return "Q5_0";
        case T_Q2_0: return "Q2_0"; case T_IQ1_S: return "IQ1_S"; case T_NVFP4: return "NVFP4";
        case T_BF16: return "BF16"; case T_F16: return "F16";
    }
    die("twodsd_runner: no kernel for type %u", t);
}

static const char * moe_tname(const gpu_mat & w) {
    if (w.raw_layout && w.type == T_Q8_0) return "Q8_0_RAW";
    return tname(w.type);
}

static uint32_t unit_of(uint32_t t) {
    switch (t) {
        case T_Q4_K: case T_Q8_0: case T_Q5_0: return 32;
        case T_Q6_K: case T_Q2_0: case T_IQ1_S: case T_NVFP4: case T_BF16: case T_F16: return 16;
    }
    die("twodsd_runner: no unit for type %u", t);
}

static uint32_t lpr_for(uint32_t t, uint32_t K) {
    const uint32_t units = K / unit_of(t);
    if (units % 8 == 0 && units >= 48) return 8;
    if (units % 16 == 0) return 16;
    return 4;
}

} // namespace

int twodsd_runner::plane_id(int ip, int idx) const {
    if (ip < hp.loop_start) return ip;
    if (ip < hp.loop_end) {
        return idx == 1 ? ip : (hp.n_layer + (idx - 2) * (hp.loop_end - hp.loop_start) + (ip - hp.loop_start));
    }
    if (idx == R) return ip;
    const int ei = depth_to_early_idx[idx];
    if (ei < 0) die("twodsd_runner: coda depth %d not in readout_depths", idx);
    return hp.n_slots() + ei * (hp.n_layer - hp.loop_end) + (ip - hp.loop_end);
}

twodsd_runner::twodsd_runner(model & m, engine & eng, vk_context & vk_,
                             const std::vector<int> & readout_depths_,
                             const std::vector<int> & feature_layers_,
                             bool final_feature_,
                             bool verbose)
    : R(m.hp.n_passes), max_len(eng.n_ctx), readout_depths(readout_depths_),
      M(m), E(eng), vk(vk_), hp(m.hp),
      feature_layers(feature_layers_), final_feature(final_feature_) {
    std::sort(readout_depths.begin(), readout_depths.end());
    readout_depths.erase(std::unique(readout_depths.begin(), readout_depths.end()), readout_depths.end());
    if (readout_depths.empty() || readout_depths.back() != R || readout_depths.front() < 1)
        die("twodsd_runner: invalid readout_depths (must be in [1..R] and include R=%d)", R);

    depth_to_ro_idx.assign(R + 1, -1);
    depth_to_early_idx.assign(R + 1, -1);
    for (int i = 0; i < (int) readout_depths.size(); ++i) {
        const int d = readout_depths[i];
        depth_to_ro_idx[d] = i;
        if (d < R) {
            depth_to_early_idx[d] = (int) early_depths.size();
            early_depths.push_back(d);
        }
    }

    tap_of_layer.assign(hp.n_layer, -1);
    for (int i = 0; i < (int) feature_layers.size(); ++i) {
        const int fl = feature_layers[i];
        if (fl < 0 || fl >= hp.n_layer) die("twodsd_runner: invalid feature layer %d", fl);
        tap_of_layer[fl] = i;
    }
    if (final_feature) final_tap_idx = (int) feature_layers.size();
    feat_dim = (int) (feature_layers.size() + (final_feature ? 1 : 0)) * hp.n_embd;

    const int base_slots = hp.n_slots();
    const int coda_len = hp.n_layer - hp.loop_end;
    const int n_extra = (int) early_depths.size() * coda_len;
    n_planes = base_slots + n_extra;

    // 1. Allocate extra prefix KV/conv buffers for early coda depths (< R)
    const size_t codes = E.kv == kv_type::f16 ? hp.head_dim * 2 : E.kv == kv_type::tq4 ? 64 : 48;
    const size_t scale = E.kv == kv_type::f16 ? 0 : 4;
    size_t extra_kv_bytes = 0;
    if (n_extra > 0) {
        extra_conv_buf = vk.alloc((size_t) n_extra * engine::RING * CONV_CH * 4, "2dsd extra conv");
        memset(extra_conv_buf.host, 0, extra_conv_buf.size);
        extra_kv_bufs.reserve(n_extra);
        for (int ei = 0; ei < (int) early_depths.size(); ++ei) {
            for (int c = 0; c < coda_len; ++c) {
                const int ip = hp.loop_end + c;
                const uint32_t pcells = hp.is_swa[ip] ? (uint32_t) E.swa_cells : (uint32_t) E.n_ctx;
                const size_t rows = (size_t) pcells * hp.n_head_kv;
                const size_t plane_sz = align256(rows * (codes + scale));
                extra_kv_bufs.push_back(vk.alloc(2 * plane_sz, "2dsd extra kv"));
                extra_kv_bytes += 2 * plane_sz;
            }
        }
    }

    // 2. Allocate tree KV + tree conv buffers for all n_planes (MAX_NODES cells per plane)
    const size_t tree_rows = (size_t) MAX_NODES * hp.n_head_kv;
    const size_t tree_plane_sz = align256(tree_rows * (codes + scale));
    tree_kv_bufs.reserve(n_planes);
    size_t tree_kv_bytes = 0;
    for (int p = 0; p < n_planes; ++p) {
        tree_kv_bufs.push_back(vk.alloc(2 * tree_plane_sz, "2dsd tree kv"));
        tree_kv_bytes += 2 * tree_plane_sz;
    }
    tree_conv_buf = vk.alloc((size_t) n_planes * MAX_NODES * CONV_CH * 4, "2dsd tree conv");
    memset(tree_conv_buf.host, 0, tree_conv_buf.size);

    // 3. Build GPU plane descriptor table (64 B / plane)
    planes_buf = vk.alloc((size_t) n_planes * sizeof(plane_desc_gpu), "2dsd planes");
    auto * pd = (plane_desc_gpu *) planes_buf.host;
    for (int p = 0; p < n_planes; ++p) {
        if (p < base_slots) {
            pd[p].pk = E.k_cache[p];
            pd[p].pv = E.v_cache[p];
            pd[p].pconv = E.ring[p];
            pd[p].cells = E.cells[p];
        } else {
            const int ex = p - base_slots;
            const int ip = hp.loop_end + (ex % coda_len);
            const uint32_t pcells = hp.is_swa[ip] ? (uint32_t) E.swa_cells : (uint32_t) E.n_ctx;
            const size_t plane_sz = extra_kv_bufs[ex].size / 2;
            pd[p].pk = extra_kv_bufs[ex].addr;
            pd[p].pv = extra_kv_bufs[ex].addr + plane_sz;
            pd[p].pconv = extra_conv_buf.addr + (size_t) ex * engine::RING * CONV_CH * 4;
            pd[p].cells = pcells;
        }
        pd[p].tk = tree_kv_bufs[p].addr;
        pd[p].tv = tree_kv_bufs[p].addr + tree_plane_sz;
        pd[p].tconv = tree_conv_buf.addr + (size_t) p * MAX_NODES * CONV_CH * 4;
        pd[p].tree_cells = MAX_NODES;
    }

    // 4. Allocate node state, feature banks, scratch work buffers, RowMeta, index arrays, commit jobs
    size_t off = 0;
    auto take = [&](size_t bytes) { size_t o = off; off += align256(bytes); return o; };
    const size_t Emb = hp.n_embd;
    const size_t NV = (size_t) MAX_NODES * Emb * 4;
    size_t o_nb0 = take(NV), o_npre = take(NV), o_nh12 = take(NV), o_no17 = take(NV);
    size_t o_nfeat = 0, o_pfeat = 0, o_cfeat = 0;
    if (feat_dim > 0) {
        o_nfeat = take((size_t) (readout_depths.size() + 1) * MAX_NODES * feat_dim * 4);
        o_pfeat = take((size_t) PREFILL_FEAT_CHUNK * feat_dim * 4);
        o_cfeat = take((size_t) MAX_NODES * feat_dim * 4);
    }
    size_t o_wb0 = take(NV), o_wpre = take(NV), o_wh12 = take(NV), o_wo17 = take(NV);
    size_t o_lh12 = take(NV), o_lo17 = take(NV);
    size_t o_scur = take(3 * NV), o_sinvc = take((size_t) MAX_NODES * 4 * 4), o_sctl = take(3 * NV);
    size_t o_rmeta = take((size_t) hp.n_slots() * MAX_NODES * META_STRIDE * 4);
    size_t o_idx = take(8192 * 4);
    size_t o_cjobs = take((size_t) n_planes * MAX_NODES * sizeof(commit_job_gpu));

    state_buf = vk.alloc(off, "2dsd runner state");
    memset(state_buf.host, 0, off);
    const uint64_t ba = state_buf.addr;
    b_node_b0 = ba + o_nb0; b_node_pre = ba + o_npre; b_node_h12 = ba + o_nh12; b_node_o17 = ba + o_no17;
    if (feat_dim > 0) {
        b_node_feat = ba + o_nfeat;
        b_prefill_feat = ba + o_pfeat;
        b_commit_feat = ba + o_cfeat;
    }
    b_work_b0 = ba + o_wb0; b_work_pre = ba + o_wpre; b_work_h12 = ba + o_wh12; b_work_o17 = ba + o_wo17;
    b_later_h12 = ba + o_lh12; b_later_o17 = ba + o_lo17;
    b_sub_cur = ba + o_scur; b_sub_invc = ba + o_sinvc; b_sub_ctl = ba + o_sctl;
    b_row_meta = ba + o_rmeta; b_idx_buf = ba + o_idx; b_commit_jobs = ba + o_cjobs;

    h_row_meta = (uint32_t *) (state_buf.host + o_rmeta);
    h_idx_buf = (uint32_t *) (state_buf.host + o_idx);
    h_commit_jobs = (commit_job_gpu *) (state_buf.host + o_cjobs);

    // 5. Logits staging chunk (native GPU memory for fast LM-head write + argmax read) + host-readback argmax
    logits_buf = vk.alloc((size_t) LOGIT_CHUNK * hp.n_vocab * 4, "2dsd logits", /*host_read=*/false);
    argmax_buf = vk.alloc((size_t) MAX_NODES * 4, "2dsd argmax", /*host_read=*/true);
    h_argmax = (uint32_t *) argmax_buf.host;

    reset();

    if (verbose) {
        fprintf(stderr, "2dsd runner: R=%d, planes=%d (%d extra coda), extra_kv=%.0f MiB, tree_kv=%.0f MiB, tree_conv=%.0f MiB, state=%.0f MiB\n",
                R, n_planes, n_extra, extra_kv_bytes / 1048576.0, tree_kv_bytes / 1048576.0,
                tree_conv_buf.size / 1048576.0, (state_buf.size + logits_buf.size) / 1048576.0);
    }
}

twodsd_runner::~twodsd_runner() {
    for (auto & b : extra_kv_bufs) vk.free(b);
    if (extra_conv_buf.buf) vk.free(extra_conv_buf);
    for (auto & b : tree_kv_bufs) vk.free(b);
    vk.free(tree_conv_buf);
    vk.free(planes_buf);
    vk.free(state_buf);
    vk.free(logits_buf);
    if (logits_host_buf.buf) vk.free(logits_host_buf);
    vk.free(argmax_buf);
}

void twodsd_runner::reset() {
    E.reset();
    prefix_length = 0;
    nodes.clear();
    free_slots.resize(MAX_NODES);
    for (int i = 0; i < MAX_NODES; ++i) free_slots[i] = MAX_NODES - 1 - i;
    idx_cursor = 0;
}

void twodsd_runner::push_dispatch(const vk_pipeline & p, const void * push, size_t bytes,
                                  uint32_t gx, uint32_t gy, uint32_t gz, bool barrier) {
    uint8_t buf[192]{};
    memcpy(buf, push, std::min(bytes, sizeof(buf)));
    E.dispatch(p, buf, gx, gy, gz, barrier);
}

void twodsd_runner::push_dispatch_indirect(const vk_pipeline & p, const void * push, size_t bytes,
                                           VkDeviceSize ind_off, bool barrier, bool pre_barrier) {
    uint8_t buf[192]{};
    memcpy(buf, push, std::min(bytes, sizeof(buf)));
    E.dispatch_indirect(p, buf, ind_off, barrier, pre_barrier);
}

uint64_t twodsd_runner::upload_u32_vec(const std::vector<uint32_t> & v) {
    if (v.empty()) return 0ul;
    const size_t align4 = (idx_cursor + 3) & ~size_t(3);
    if (align4 + v.size() > 8192) die("twodsd_runner: idx_buf overflow");
    memcpy(h_idx_buf + align4, v.data(), v.size() * 4);
    const uint64_t addr = b_idx_buf + align4 * 4;
    idx_cursor = align4 + v.size();
    return addr;
}

void twodsd_runner::gather_f32(uint64_t src, uint64_t dst, uint64_t idx, uint32_t dim, uint32_t n,
                               uint32_t src_stride, uint32_t src_off, uint32_t dst_stride, uint32_t dst_off) {
    if (n == 0 || dim == 0) return;
    gather_scatter_push p{src, dst, idx, dim, n, src_stride, src_off, dst_stride, dst_off, 0u, 0u};
    push_dispatch(E.pipe("tree_gather_f32", 256, 16), &p, sizeof(p), (dim + 255) / 256, n);
}

void twodsd_runner::scatter_f32(uint64_t src, uint64_t dst, uint64_t idx, uint32_t dim, uint32_t n,
                                uint32_t src_stride, uint32_t src_off, uint32_t dst_stride, uint32_t dst_off) {
    if (n == 0 || dim == 0) return;
    gather_scatter_push p{src, dst, idx, dim, n, src_stride, src_off, dst_stride, dst_off, 0u, 0u};
    push_dispatch(E.pipe("tree_scatter_f32", 256, 16), &p, sizeof(p), (dim + 255) / 256, n);
}

const float * twodsd_runner::prefill(const std::vector<int32_t> & toks, twodsd_drafter * drafter) {
    if (toks.empty()) die("twodsd_runner::prefill: empty prompt");
    if ((int) toks.size() > max_len) die("twodsd_runner::prefill: prompt %zu > ctx %d", toks.size(), max_len);
    if (M.experts_unloaded()) M.reload_experts(true);
    const double t0 = now_s();

    const int chunk_max = std::min(E.ubatch, (drafter && feat_dim > 0) ? PREFILL_FEAT_CHUNK : engine::MAX_T);
    const int S = hp.loop_start, Eend = hp.loop_end, coda_len = hp.n_layer - Eend;
    const uint32_t Emb = (uint32_t) hp.n_embd;

    auto next_buf = [&](uint64_t avoid) { return avoid == E.b_A ? E.b_B : E.b_A; };
    auto capture_feat = [&](int tap_idx, uint64_t src, int n) {
        if (!drafter || feat_dim == 0 || tap_idx < 0) return;
        scatter_f32(src, b_prefill_feat, 0ul, Emb, (uint32_t) n, Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_idx * Emb);
    };

    for (size_t off = 0; off < toks.size(); off += (size_t) chunk_max) {
        const int n = (int) std::min<size_t>((size_t) chunk_max, toks.size() - off);
        const bool is_last = (off + (size_t) n == toks.size());
        const int pos0 = prefix_length;

        E.ntok = n;
        for (int t = 0; t < n; ++t) M.embed(toks[off + t], (float *) E.h_emb + (size_t) t * Emb);

        E.begin_cb();

        std::vector<uint64_t> blocks;
        uint64_t cur = E.b_emb;

        // 1. Prelude
        for (int ip = 0; ip < S; ++ip) {
            capture_feat(tap_of_layer[ip], cur, n);
            const uint64_t out = (ip + 1 == S) ? E.b_h6 : next_buf(cur);
            const int next_ip = (ip + 1 < hp.n_layer) ? ip + 1 : -1;
            cur = E.layer(ip, ip, cur, out, blocks, nullptr, 0, next_ip);
        }
        const uint64_t prelude = cur;
        const std::vector<uint64_t> prelude_blocks = blocks;

        // 2. Core passes 0..R-1 (depths 1..R), plus early coda for depths < R in readout_depths
        std::vector<uint64_t> bank;
        uint64_t bank_out = 0;
        for (int pass = 0; pass < R; ++pass) {
            const int depth = pass + 1;
            if (pass > 0) {
                bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks;
            }
            for (int ip = S; ip < Eend; ++ip) {
                if (depth == R) capture_feat(tap_of_layer[ip], cur, n);
                const int slot = pass == 0 ? ip : hp.n_layer + (pass - 1) * (Eend - S) + (ip - S);
                uint64_t out;
                if (ip + 1 == Eend) out = E.b_out17[pass & 1];
                else if ((ip + 1) % hp.block_size == 0) out = E.b_h12[pass & 1];
                else out = next_buf(cur);
                const int next_ip = (ip + 1 < Eend) ? ip + 1 : (pass + 1 == R && Eend < hp.n_layer ? Eend : -1);
                cur = E.layer(slot, ip, cur, out, blocks, pass > 0 ? &bank : nullptr, bank_out, next_ip);
            }

            // Populate early coda prefix KV & conv caches for depth < R
            if (depth < R && depth_to_early_idx[depth] >= 0) {
                const int ei = depth_to_early_idx[depth];
                std::vector<uint64_t> early_blocks = blocks;
                uint64_t early_cur = cur;
                std::vector<uint64_t> saved_k(coda_len), saved_v(coda_len), saved_r(coda_len);
                for (int c = 0; c < coda_len; ++c) {
                    const int ip = Eend + c;
                    const int ex = ei * coda_len + c;
                    saved_k[c] = E.k_cache[ip];
                    saved_v[c] = E.v_cache[ip];
                    saved_r[c] = E.ring[ip];
                    const size_t plane_sz = extra_kv_bufs[ex].size / 2;
                    E.k_cache[ip] = extra_kv_bufs[ex].addr;
                    E.v_cache[ip] = extra_kv_bufs[ex].addr + plane_sz;
                    E.ring[ip] = extra_conv_buf.addr + (size_t) ex * engine::RING * CONV_CH * 4;
                }
                for (int ip = Eend; ip < hp.n_layer; ++ip) {
                    const int next_ip = (ip + 1 < hp.n_layer) ? ip + 1 : -1;
                    early_cur = E.layer(ip, ip, early_cur, next_buf(early_cur), early_blocks, nullptr, 0, next_ip);
                }
                for (int c = 0; c < coda_len; ++c) {
                    const int ip = Eend + c;
                    E.k_cache[ip] = saved_k[c];
                    E.v_cache[ip] = saved_v[c];
                    E.ring[ip] = saved_r[c];
                }
            }
        }

        // 3. Final coda (depth R)
        for (int ip = Eend; ip < hp.n_layer; ++ip) {
            capture_feat(tap_of_layer[ip], cur, n);
            const int next_ip = (ip + 1 < hp.n_layer) ? ip + 1 : -1;
            cur = E.layer(ip, ip, cur, next_buf(cur), blocks, nullptr, 0, next_ip);
        }

        // 4. Final output (logits on last chunk; or norm-only if final_feature needed on earlier chunks)
        if (is_last) {
            E.output(cur, blocks, false);
            if (drafter && final_feature) capture_feat(final_tap_idx, E.b_fin, n);
        } else if (drafter && final_feature) {
            std::vector<uint64_t> st = blocks;
            st.push_back(cur);
            E.mix(st, M.output_res_query, 1, E.b_fin, &M.output_norm, 0, 0);
            capture_feat(final_tap_idx, E.b_fin, n);
        }

        E.flush_cb();
        E.pos += n;
        prefix_length += n;

        if (is_last) {
            prefill_last_logits.resize(hp.n_vocab);
            memcpy(prefill_last_logits.data(), E.out_logits.host, (size_t) hp.n_vocab * 4);
        }

        if (drafter && feat_dim > 0) {
            drafter->extend_prefix(b_prefill_feat, (uint32_t) feat_dim, pos0, n);
        }
    }

    timing.prefill_s += now_s() - t0;
    return prefill_last_logits.data();
}

void twodsd_runner::register_many(const std::vector<twodsd_node_reg> & regs) {
    for (const auto & r : regs) {
        if (nodes.count(r.node_id)) die("twodsd_runner: duplicate node_id %d", r.node_id);
        if (free_slots.empty()) die("twodsd_runner: out of tree node slots (MAX_NODES=%d)", MAX_NODES);
        const int slot = free_slots.back();
        free_slots.pop_back();
        node_info ni;
        ni.slot = slot;
        ni.parent_id = r.parent_id;
        ni.token = r.token;
        if (r.parent_id < 0) {
            ni.pos = prefix_length;
        } else {
            auto it = nodes.find(r.parent_id);
            if (it == nodes.end()) die("twodsd_runner: missing parent %d for node %d", r.parent_id, r.node_id);
            ni.pos = it->second.pos + 1;
        }
        ni.depth = 0;
        nodes.emplace(r.node_id, ni);
    }
    timing.peak_live_nodes = std::max(timing.peak_live_nodes, (int) nodes.size());
}

void twodsd_runner::release(const std::vector<int> & node_ids) {
    for (int id : node_ids) {
        auto it = nodes.find(id);
        if (it == nodes.end()) continue;
        free_slots.push_back(it->second.slot);
        nodes.erase(it);
    }
}

void twodsd_runner::commit(const std::vector<int> & node_ids, twodsd_drafter * drafter) {
    if (node_ids.empty()) return;
    const double t0 = now_s();
    idx_cursor = 0;

    const int m = (int) node_ids.size();
    const int old_prefix = prefix_length;
    std::vector<uint32_t> slots(m);
    std::vector<uint32_t> feat_src_idx(m);
    const int r_ro_idx = depth_to_ro_idx[R];

    for (int i = 0; i < m; ++i) {
        auto it = nodes.find(node_ids[i]);
        if (it == nodes.end()) die("twodsd_runner::commit: unknown node %d", node_ids[i]);
        const auto & ni = it->second;
        if (ni.pos != old_prefix + i)
            die("twodsd_runner::commit: non-contiguous pos %d (expected %d)", ni.pos, old_prefix + i);
        if (ni.depth != R)
            die("twodsd_runner::commit: node %d at depth %d != R=%d", node_ids[i], ni.depth, R);
        slots[i] = (uint32_t) ni.slot;
        feat_src_idx[i] = (uint32_t) (r_ro_idx * MAX_NODES + ni.slot);
    }

    // Build all commit jobs on host (contiguous across chunks of <= RING to avoid conv ring collisions)
    size_t job_cursor = 0;
    std::vector<std::pair<size_t, size_t>> chunks;
    for (int c0 = 0; c0 < m; c0 += engine::RING) {
        const int cn = std::min(engine::RING, m - c0);
        const size_t start = job_cursor;
        for (int i = 0; i < cn; ++i) {
            const uint32_t slot = slots[c0 + i];
            const uint32_t pos = (uint32_t) (old_prefix + c0 + i);
            for (int p = 0; p < n_planes; ++p) {
                h_commit_jobs[job_cursor++] = {planes_buf.addr + (uint64_t) p * sizeof(plane_desc_gpu), slot, pos};
            }
        }
        chunks.emplace_back(start, job_cursor - start);
    }

    const uint64_t feat_idx_addr = (drafter && feat_dim > 0) ? upload_u32_vec(feat_src_idx) : 0ul;

    E.begin_cb();
    const std::string cpipe = std::string("tree_commit_") + kv_name(E.kv);
    for (const auto & [start, count] : chunks) {
        commit_push cp{b_commit_jobs + start * sizeof(commit_job_gpu), (uint32_t) count, (uint32_t) engine::RING};
        push_dispatch(E.pipe(cpipe, 256, 16), &cp, sizeof(cp), (uint32_t) count, 3, 1);
    }
    if (drafter && feat_dim > 0) {
        gather_f32(b_node_feat, b_commit_feat, feat_idx_addr, (uint32_t) feat_dim, (uint32_t) m,
                   (uint32_t) feat_dim, 0u, (uint32_t) feat_dim, 0u);
    }
    E.flush_cb();

    // Update prefix length, detach surviving children of last committed node, and release committed slots
    const int last_committed = node_ids.back();
    prefix_length += m;
    E.pos = prefix_length;
    for (int id : node_ids) {
        auto it = nodes.find(id);
        free_slots.push_back(it->second.slot);
        nodes.erase(it);
    }
    for (auto & [id, ni] : nodes) {
        if (ni.parent_id == last_committed) ni.parent_id = -1;
    }

    if (drafter && feat_dim > 0) {
        drafter->extend_prefix(b_commit_feat, (uint32_t) feat_dim, old_prefix, m);
    }
    timing.commit_s += now_s() - t0;
}

void twodsd_runner::gather_span_features(const std::vector<std::pair<int, std::vector<int>>> & spans,
                                         uint64_t dst_addr, std::vector<int> & out_span_offs) {
    const double t0 = now_s();
    idx_cursor = 0;
    out_span_offs.resize(spans.size());
    std::vector<uint32_t> src_idx;
    for (size_t i = 0; i < spans.size(); ++i) {
        const int depth = spans[i].first;
        const auto & ids = spans[i].second;
        out_span_offs[i] = (int) src_idx.size();
        if (ids.empty()) continue;
        const int ro_idx = depth_to_ro_idx[depth];
        if (ro_idx < 0) die("twodsd_runner::gather_span_features: depth %d not a readout depth", depth);
        for (int nid : ids) {
            auto it = nodes.find(nid);
            if (it == nodes.end()) die("twodsd_runner::gather_span_features: missing node %d", nid);
            src_idx.push_back((uint32_t) (ro_idx * MAX_NODES + it->second.slot));
        }
    }
    if (!src_idx.empty()) {
        if ((int) src_idx.size() > twodsd_drafter::MAX_TOTAL_SPAN)
            die("twodsd_runner::gather_span_features: %zu > MAX_TOTAL_SPAN", src_idx.size());
        const uint64_t idx_addr = upload_u32_vec(src_idx);
        E.begin_cb();
        gather_f32(b_node_feat, dst_addr, idx_addr, (uint32_t) feat_dim, (uint32_t) src_idx.size(),
                   (uint32_t) feat_dim, 0u, (uint32_t) feat_dim, 0u);
        E.flush_cb();
    }
    timing.span_s += now_s() - t0;
}

void twodsd_runner::build_row_meta(int ip, int row_idx, const node_info & ni, int plane) {
    // Reconstruct tree path from prefix_length..ni.pos (reversed walk via parent_id)
    int path_slots[MAX_PATH];
    int path_len = 0;
    const node_info * cur = &ni;
    while (cur != nullptr) {
        if (path_len >= MAX_PATH) die("twodsd_runner: path length exceeded %d", MAX_PATH);
        path_slots[path_len++] = cur->slot;
        if (cur->parent_id < 0) break;
        auto it = nodes.find(cur->parent_id);
        if (it == nodes.end()) die("twodsd_runner: broken parent link %d", cur->parent_id);
        cur = &it->second;
    }
    std::reverse(path_slots, path_slots + path_len);
    if (ni.pos - prefix_length + 1 != path_len)
        die("twodsd_runner: path_len mismatch (pos=%d, prefix=%d, path_len=%d)", ni.pos, prefix_length, path_len);

    uint32_t * m = h_row_meta + ((size_t) ip * MAX_NODES + row_idx) * META_STRIDE;
    m[0] = (uint32_t) ni.slot;
    m[1] = (uint32_t) ni.pos;
    m[2] = (uint32_t) plane;

    uint32_t hmask = 0;
    for (int k = 0; k < 3; ++k) {
        const int hpos = ni.pos - 3 + k;
        if (hpos < 0) {
            m[4 + k] = 0xFFFFFFFFu;
        } else if (hpos < prefix_length) {
            m[4 + k] = (uint32_t) hpos;
        } else {
            hmask |= (1u << k);
            m[4 + k] = (uint32_t) path_slots[hpos - prefix_length];
        }
    }
    m[3] = hmask;
    m[7] = (uint32_t) path_len;
    for (int j = 0; j < path_len; ++j) m[8 + j] = (uint32_t) path_slots[j];
}

uint64_t twodsd_runner::tree_layer(int ip, int n_rows, uint64_t meta_addr, uint32_t max_pos,
                                   uint64_t in, uint64_t out, std::vector<uint64_t> & blocks,
                                   const later_ctx & later) {
    const auto & L = M.layers[ip];
    const bool swa = hp.is_swa[ip];
    const uint32_t Emb = (uint32_t) hp.n_embd;
    const int nt = n_rows == 1 ? 1 : engine::NT;

    E.ntok = n_rows;

    // ---- 1. Attention inputs (fresh / all-later / mixed) ---------------------------------------
    uint64_t nw[3];
    if (swa) nw[0] = nw[1] = nw[2] = L.attn_norm;
    else { nw[0] = L.q_norm; nw[1] = L.k_norm; nw[2] = L.v_norm; }

    const bool has_later = later.n_later > 0;
    const bool all_later = later.n_later == n_rows;
    const int nin = (swa && !has_later) ? 1 : 3;
    const uint64_t xnq = n_rows <= engine::NT ? E.b_xnq : 0;

    auto run_ctrl = [&](int nc, uint64_t cur_addr, uint64_t invc_addr, uint64_t msg_addr, uint64_t invm_addr,
                        uint64_t out_addr, uint32_t cbase, uint32_t nchan, uint32_t cur_cs, uint32_t cur_ts,
                        uint32_t invc_cs, uint32_t invc_ts, uint32_t out_cs, uint32_t out_ts) {
        ctrl_push c{};
        c.W = L.ctrl; c.CUR = cur_addr; c.MSG = msg_addr; c.G = E.b_g; c.OUT = out_addr;
        c.INVC = invc_addr; c.INVM = invm_addr;
        c.cur_cs = cur_cs; c.cur_ts = cur_ts; c.cbase = cbase;
        c.out_cs = out_cs; c.out_ts = out_ts; c.n = Emb; c.rank = hp.gate_rank;
        c.invc_cs = invc_cs; c.invc_ts = invc_ts; c.ntok = (uint32_t) nc;
        if (nc > engine::NT) {
            const uint32_t ttiles = ((uint32_t) nc + 63) / 64;
            push_dispatch(E.pipe("ctrl_down_xmx", 256, 16), &c, sizeof(c), ttiles, nchan, 1);
            push_dispatch(E.pipe("ctrl_apply_xmx", 256, 16), &c, sizeof(c), ttiles, Emb / 32, nchan);
        } else {
            const uint32_t tt = nc == 1 ? 1 : 8, tiles = ((uint32_t) nc + tt - 1) / tt;
            push_dispatch(E.pipe("ctrl_down_t" + std::to_string(tt), 64, 16), &c, sizeof(c), hp.gate_rank, nchan, tiles);
            push_dispatch(E.pipe("ctrl_apply_t" + std::to_string(tt), 256, 16), &c, sizeof(c), (Emb + 255) / 256, nchan, tiles);
        }
    };

    if (!has_later) {
        if (L.attn_res_query) {
            std::vector<uint64_t> st = blocks;
            st.push_back(in);
            E.mix(st, L.attn_res_query, nin, E.b_xn, nw, 0, xnq);
        } else {
            const uint64_t src[3] = {in, in, in};
            E.norm(src, Emb, nw, nin, E.b_xn, xnq);
        }
    } else if (all_later) {
        std::vector<uint64_t> st = blocks;
        st.push_back(in);
        E.mix(st, L.attn_res_query, L.attn_res_nq, E.b_mix, nullptr, E.b_inv_mix, 0, false);
        std::vector<uint64_t> bs = {later.b_h12, later.b_o17};
        E.mix(bs, L.msg_query, 4, E.b_msg, nullptr, E.b_inv_msg);
        run_ctrl(n_rows, E.b_mix, E.b_inv_mix, E.b_msg, E.b_inv_msg, E.b_ctl,
                 0, 3, L.attn_res_nq == 3 ? Emb : 0, L.attn_res_nq * Emb,
                 L.attn_res_nq == 3 ? 1 : 0, L.attn_res_nq, Emb, 3 * Emb);
        const uint64_t src[3] = {E.b_ctl, E.b_ctl + Emb * 4, E.b_ctl + 2 * Emb * 4};
        E.norm(src, 3 * Emb, nw, 3, E.b_xn, xnq);
    } else {
        // Mixed-pass core: mix all rows, broadcast into b_ctl[n_rows][3*Emb], apply ctrl on later subset & scatter back
        std::vector<uint64_t> st = blocks;
        st.push_back(in);
        E.mix(st, L.attn_res_query, L.attn_res_nq, E.b_mix, nullptr, E.b_inv_mix);
        if (L.attn_res_nq == 3) {
            scatter_f32(E.b_mix, E.b_ctl, 0ul, 3 * Emb, (uint32_t) n_rows, 3 * Emb, 0u, 3 * Emb, 0u);
        } else {
            for (uint32_t j = 0; j < 3; ++j)
                scatter_f32(E.b_mix, E.b_ctl, 0ul, Emb, (uint32_t) n_rows, Emb, 0u, 3 * Emb, j * Emb);
        }
        const uint32_t mix_dim = (uint32_t) L.attn_res_nq * Emb;
        gather_f32(E.b_mix, b_sub_cur, later.b_idx, mix_dim, (uint32_t) later.n_later, mix_dim, 0u, mix_dim, 0u);
        gather_f32(E.b_inv_mix, b_sub_invc, later.b_idx, (uint32_t) L.attn_res_nq, (uint32_t) later.n_later,
                   (uint32_t) L.attn_res_nq, 0u, (uint32_t) L.attn_res_nq, 0u);

        E.ntok = later.n_later;
        std::vector<uint64_t> bs = {later.b_h12, later.b_o17};
        E.mix(bs, L.msg_query, 4, E.b_msg, nullptr, E.b_inv_msg);
        run_ctrl(later.n_later, b_sub_cur, b_sub_invc, E.b_msg, E.b_inv_msg, b_sub_ctl,
                 0, 3, L.attn_res_nq == 3 ? Emb : 0, mix_dim,
                 L.attn_res_nq == 3 ? 1 : 0, L.attn_res_nq, Emb, 3 * Emb);
        scatter_f32(b_sub_ctl, E.b_ctl, later.b_idx, 3 * Emb, (uint32_t) later.n_later, 3 * Emb, 0u, 3 * Emb, 0u);

        E.ntok = n_rows;
        const uint64_t src[3] = {E.b_ctl, E.b_ctl + Emb * 4, E.b_ctl + 2 * Emb * 4};
        E.norm(src, 3 * Emb, nw, 3, E.b_xn, xnq);
    }

    uint64_t X[3];
    for (int j = 0; j < 3; ++j) X[j] = E.b_xnq + (uint64_t) (nin == 3 ? j : 0) * blob(Emb);

    // ---- 2. Fused QKV projections --------------------------------------------------------------
    if (n_rows <= engine::NT) {
        for (size_t gi = 0; gi < L.attn_in.size(); ++gi) {
            const auto & g = L.attn_in[gi];
            E.mvq(g.w, X, (uint32_t) nin * blob(Emb), g.b1, g.b2, E.b_qkv, QKV_STRIDE, g.yoff, 0, {}, n_rows,
                  gi + 1 == L.attn_in.size());
        }
    } else {
        E.to_f16(E.b_xn, (uint32_t) n_rows * nin * Emb, E.b_x16);
        for (const auto & g : L.attn_in) {
            if (nin == 1) {
                E.xmx_dense(g.w, E.b_x16, Emb, 0, g.w.M, E.b_qkv, QKV_STRIDE, g.yoff, false);
            } else {
                const uint32_t bounds[4] = {0, g.b1, g.b2, g.w.M};
                for (int s = 0; s < 3; ++s) {
                    if (bounds[s] == bounds[s + 1]) continue;
                    E.xmx_dense(g.w, E.b_x16 + (uint64_t) s * Emb * 2, (uint32_t) nin * Emb,
                                bounds[s], bounds[s + 1], E.b_qkv, QKV_STRIDE, g.yoff, false);
                }
            }
        }
        vk.barrier(E.cb);
    }

    // ---- 3. Tree conv / clip / tree KV write (2-phase: avoids parent-child race in same batch) -
    {
        attn_prep_tree_push p{};
        p.QKV = E.b_qkv; p.PLANES = planes_buf.addr; p.META = meta_addr;
        p.KCONV = L.k_conv; p.VCONV = L.v_conv; p.QCLIP = L.q_clip; p.RCLIP = L.rel_clip;
        p.QOUT = E.b_q; p.ROUT = E.b_r;
        p.ntok = (uint32_t) n_rows; p.ring = engine::RING; p.full = swa ? 0u : 1u;
        p.alpha = hp.log_alpha; p.inv_floor = 1.0f / hp.log_floor; p.qk_clip = hp.qk_clip; p.rel_clip = hp.rel_clip;
        push_dispatch(E.pipe("attn_prep_tree_p0", 128, 16), &p, sizeof(p), 16, (uint32_t) n_rows);
        push_dispatch(E.pipe(std::string("attn_prep_tree_p1_") + kv_name(E.kv), 128, 32), &p, sizeof(p), 41, (uint32_t) n_rows);
    }

    // ---- 4. Tree Split-K attention + combine ---------------------------------------------------
    {
        uint32_t max_k = max_pos + 1u;
        if (swa && max_k > (uint32_t) hp.n_swa) max_k = (uint32_t) hp.n_swa;
        const uint32_t nsplit_cap = std::min<uint32_t>((uint32_t) engine::NSPLIT_MAX, 1024u / std::max<uint32_t>(1u, (uint32_t) n_rows));
        const uint32_t nsplit = std::min<uint32_t>(nsplit_cap, std::max<uint32_t>(1u, (max_k + 127u) / 128u));

        attn_tree_push ap{};
        ap.Q = E.b_q; ap.R = E.b_r; ap.QKV = E.b_qkv; ap.PLANES = planes_buf.addr; ap.META = meta_addr;
        ap.RELB = L.rel_bias; ap.PART = E.b_part;
        ap.prefix_len = (uint32_t) prefix_length; ap.ntok = (uint32_t) n_rows;
        ap.window = swa ? (uint32_t) hp.n_swa : 0u; ap.extent = (uint32_t) hp.n_rel_extent;
        ap.nsplit = nsplit; ap.scale = 1.0f / sqrtf((float) hp.head_dim);
        push_dispatch(E.pipe(std::string("attn_tree_") + kv_name(E.kv), 128, 16), &ap, sizeof(ap),
                      (uint32_t) hp.n_head_kv, nsplit, (uint32_t) n_rows);

        comb_push cp{E.b_part, E.b_qkv, E.b_attn, E.b_attnq, nsplit, 0u};
        push_dispatch(E.pipe(std::string("attn_combine_") + kv_name(E.kv), 128, 32), &cp, sizeof(cp),
                      (uint32_t) hp.n_head, (uint32_t) n_rows);
    }

    // ---- 5. Output projection + tree post-conv + residual (or new block) -----------------------
    const bool block_start = (ip % hp.block_size) == 0;
    if (n_rows <= engine::NT) {
        const uint64_t Xa[3] = {E.b_attnq, E.b_attnq, E.b_attnq};
        E.mvq(L.wo, Xa, blob(3072), L.wo.M, L.wo.M, E.b_mo, Emb, 0, /*epi=*/0, {}, n_rows);
    } else {
        E.to_f16(E.b_attn, (uint32_t) n_rows * 3072, E.b_x16);
        E.xmx_dense(L.wo, E.b_x16, 3072, 0, L.wo.M, E.b_mo, Emb, 0, true);
    }
    {
        conv_res_tree_push cp{};
        cp.MO = E.b_mo; cp.Y = E.b_F; cp.RES = block_start ? 0ul : in;
        cp.PLANES = planes_buf.addr; cp.META = meta_addr; cp.CW = L.attn_post_conv; cp.WTS = 0ul;
        cp.M = Emb; cp.n_used = 1u; cp.ntok = (uint32_t) n_rows; cp.ring = engine::RING; cp.chan_off = 2048u;
        push_dispatch(E.pipe("conv_res_tree_p0", 256, 16), &cp, sizeof(cp), (Emb + 255) / 256, (uint32_t) n_rows);
        push_dispatch(E.pipe("conv_res_tree_p1", 256, 16), &cp, sizeof(cp), (Emb + 255) / 256, (uint32_t) n_rows);
    }
    if (block_start) blocks.push_back(in);

    // ---- 6. MoE (fresh / all-later / mixed) ----------------------------------------------------
    constexpr int MOE_MM_MAX = 64;
    const uint64_t moeq = n_rows <= MOE_MM_MAX ? E.b_moeq : 0;
    {
        std::vector<uint64_t> st = blocks;
        st.push_back(E.b_F);
        if (!has_later) {
            E.mix(st, L.ffn_res_query, 1, E.b_moe_xn, &L.ffn_norm, 0, moeq);
        } else if (all_later) {
            E.mix(st, L.ffn_res_query, 1, E.b_moe_in, nullptr, E.b_inv_ffn);
            run_ctrl(n_rows, E.b_moe_in, E.b_inv_ffn, E.b_msg, E.b_inv_msg, E.b_moe_ctl,
                     3, 1, 0, Emb, 0, 1, 0, Emb);
            E.norm(&E.b_moe_ctl, Emb, &L.ffn_norm, 1, E.b_moe_xn, moeq);
        } else {
            E.mix(st, L.ffn_res_query, 1, E.b_moe_in, nullptr, E.b_inv_ffn);
            gather_f32(E.b_moe_in, b_sub_cur, later.b_idx, Emb, (uint32_t) later.n_later, Emb, 0u, Emb, 0u);
            gather_f32(E.b_inv_ffn, b_sub_invc, later.b_idx, 1u, (uint32_t) later.n_later, 1u, 0u, 1u, 0u);
            run_ctrl(later.n_later, b_sub_cur, b_sub_invc, E.b_msg, E.b_inv_msg, b_sub_ctl,
                     3, 1, 0, Emb, 0, 1, 0, Emb);
            scatter_f32(b_sub_ctl, E.b_moe_in, later.b_idx, Emb, (uint32_t) later.n_later, Emb, 0u, Emb, 0u);
            E.norm(&E.b_moe_in, Emb, &L.ffn_norm, 1, E.b_moe_xn, moeq);
        }
    }

    // Router
    if (n_rows <= engine::NT) {
        router_push rp{};
        rp.W = L.router.q; rp.X = E.b_moe_xn; rp.Y = E.b_logit; rp.BIAS = L.probs_b;
        rp.IDS = E.b_ids; rp.WTS = E.b_wts; rp.COUNTER = E.b_counter;
        rp.K = L.router.K; rp.M = L.router.M; rp.blk_row = L.router.blk_row;
        rp.ntok = (uint32_t) n_rows; rp.xstride = Emb; rp.scale = hp.expert_scale;
        rp.nwg = (L.router.M + 1) / 2;
        push_dispatch(E.pipe("router_n" + std::to_string(nt), nt == 1 ? 16 : 32, 16), &rp, sizeof(rp), rp.nwg);
    } else {
        router_mm_push rp{L.router.q, E.b_moe_xn, E.b_logit, L.router.K, L.router.M, L.router.blk_row, (uint32_t) n_rows, Emb};
        push_dispatch(E.pipe("router_mm", 64, 16), &rp, sizeof(rp), L.router.M / 8, ((uint32_t) n_rows + engine::NT - 1) / engine::NT);
        topk_push kp{E.b_logit, L.probs_b, E.b_ids, E.b_wts, (uint32_t) hp.n_expert, hp.expert_scale};
        push_dispatch(E.pipe("topk", 32, 32), &kp, sizeof(kp), (uint32_t) n_rows);
    }

    const auto & wg = L.gate_up;
    const auto & wd = L.down;
    const uint32_t lpr_g = lpr_for(wg.type, wg.K), lpr_d = lpr_for(wd.type, wd.K);
    const uint32_t n_ff = wg.M / 2;

    if (n_rows > MOE_MM_MAX) {
        route_push r{E.b_ids, E.b_cnt, E.b_off, E.b_list, E.b_tiles, E.b_ind,
                     (uint32_t) n_rows * hp.n_expert_used, (uint32_t) hp.n_expert, n_ff / 32, (wd.M + 63) / 64};
        push_dispatch(E.pipe("moe_route", 256, 32), &r, sizeof(r), 1, 1, 1, false);
        E.to_f16(E.b_moe_xn, (uint32_t) n_rows * Emb, E.b_x16);
    } else {
        const uint32_t rows = MV_WG / lpr_d * R_ROWS;
        const uint32_t n_dn_blk = (wd.M + rows - 1) / rows;
        route_push r{E.b_ids, E.b_cnt, E.b_off, E.b_list, E.b_tiles, E.b_ind,
                     (uint32_t) n_rows * hp.n_expert_used, (uint32_t) hp.n_expert, n_ff / 32, n_dn_blk};
        push_dispatch(E.pipe("moe_route", 256, 32), &r, sizeof(r), 1, 1, 1, false);
    }

    // Streamed MoE expert loading (when layer is streamed)
    uint64_t slot_gu = 0, slot_dn = 0;
    if (wg.streamed) {
        vk.barrier_full(E.cb);
        VkBufferCopy rc{E.b_ids - E.act.addr, 0, (VkDeviceSize) n_rows * hp.n_expert_used * 4};
        vkCmdCopyBuffer(E.cb, E.act.buf, E.ids_host.buf, 1, &rc);
        E.flush_cb();
        const double ts0 = now_s();
        uint16_t cnt[128]{};
        uint32_t uniq[128];
        int n_uniq = 0;
        const uint32_t * ids = (const uint32_t *) E.ids_host.host;
        const int n_entries = n_rows * hp.n_expert_used;
        for (int i = 0; i < n_entries; ++i) {
            const uint32_t e = ids[i];
            if (e < (uint32_t) hp.n_expert) {
                if (cnt[e] == 0) uniq[n_uniq++] = e;
                cnt[e]++;
            }
        }
        M.ensure_experts(ip, uniq, n_uniq, cnt, n_rows, (uint64_t *) E.slot_tbl.host,
                         (uint64_t *) E.slot_tbl.host + hp.n_expert);
        E.timing.stream += now_s() - ts0;
        slot_gu = E.slot_tbl.addr;
        slot_dn = E.slot_tbl.addr + (uint64_t) hp.n_expert * 8;
        E.begin_cb();
    }

    if (n_rows > MOE_MM_MAX) {
        guxmx_push p{};
        p.Wq = wg.q; p.Ws = wg.s; p.Wh = wg.h; p.Wg = M.iq1s_grid; p.X16 = E.b_x16; p.ACT16 = E.b_act16;
        p.CNT = E.b_cnt; p.OFF = E.b_off; p.LIST = E.b_list; p.TILES = E.b_tiles;
        p.es_q = wg.es_q; p.es_s = wg.es_s; p.es_h = wg.es_h; p.ESC = wg.exp_scale; p.SLOT = slot_gu;
        p.K = wg.K; p.n_ff = n_ff; p.blk_row = wg.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = Emb; p.astride = n_ff;
        push_dispatch_indirect(E.pipe(std::string("moe_gu_xmx_") + moe_tname(wg), 512, 16), &p, sizeof(p), E.o_ind, true, true);

        dnxmx_push d{};
        d.Wq = wd.q; d.Ws = wd.s; d.Wh = wd.h; d.Wg = M.iq1s_grid; d.ACT16 = E.b_act16; d.MO = E.b_mo;
        d.CNT = E.b_cnt; d.OFF = E.b_off; d.LIST = E.b_list; d.TILES = E.b_tiles;
        d.es_q = wd.es_q; d.es_s = wd.es_s; d.es_h = wd.es_h; d.ESC = wd.exp_scale; d.SLOT = slot_dn;
        d.K = wd.K; d.M = wd.M; d.blk_row = wd.blk_row; d.astride = wd.K;
        push_dispatch_indirect(E.pipe(std::string("moe_down_xmx_") + moe_tname(wd), 512, 16), &d, sizeof(d), E.o_ind + 12, true, false);
    } else if (n_rows == 1) {
        // Single active row: run direct moe_gu_q concurrently with moe_route (no pre-barrier),
        // then one barrier_full before indirect moe_down_mm covers both b_ind/b_list and b_actq.
        gu_push p{};
        p.Wq = wg.q; p.Ws = wg.s; p.Wh = wg.h; p.Wg = M.iq1s_grid; p.X = E.b_moeq; p.ACT = E.b_actq; p.IDS = E.b_ids;
        p.es_q = wg.es_q; p.es_s = wg.es_s; p.es_h = wg.es_h; p.ESC = wg.exp_scale; p.SLOT = slot_gu;
        p.K = wg.K; p.n_ff = n_ff; p.blk_row = wg.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = blob(Emb); p.astride = blob(n_ff);
        push_dispatch(E.pipe(std::string("moe_gu_") + moe_tname(wg) + "_l" + std::to_string(lpr_g), 16 * lpr_g, 16),
                      &p, sizeof(p), n_ff / 32, hp.n_expert_used, 1, /*barrier=*/false);

        dmm_push d{};
        d.Wq = wd.q; d.Ws = wd.s; d.Wh = wd.h; d.Wg = M.iq1s_grid; d.ACT = E.b_actq; d.MO = E.b_mo;
        d.CNT = E.b_cnt; d.OFF = E.b_off; d.LIST = E.b_list; d.TILES = E.b_tiles;
        d.es_q = wd.es_q; d.es_s = wd.es_s; d.es_h = wd.es_h; d.ESC = wd.exp_scale; d.SLOT = slot_dn;
        d.K = wd.K; d.M = wd.M; d.blk_row = wd.blk_row; d.astride = blob(wd.K);
        push_dispatch_indirect(E.pipe(std::string("moe_down_mm_") + moe_tname(wd) + "_l" + std::to_string(lpr_d) +
                                      "_r" + std::to_string(R_ROWS), MV_WG, 16), &d, sizeof(d), E.o_ind + 12,
                               /*barrier=*/true, /*pre_barrier=*/true);
    } else {
        gumm_push p{};
        p.Wq = wg.q; p.Ws = wg.s; p.Wh = wg.h; p.Wg = M.iq1s_grid; p.X = E.b_moeq; p.ACT = E.b_actq;
        p.CNT = E.b_cnt; p.OFF = E.b_off; p.LIST = E.b_list; p.TILES = E.b_tiles;
        p.es_q = wg.es_q; p.es_s = wg.es_s; p.es_h = wg.es_h; p.ESC = wg.exp_scale; p.SLOT = slot_gu;
        p.K = wg.K; p.n_ff = n_ff; p.blk_row = wg.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = blob(Emb); p.astride = blob(n_ff);
        push_dispatch_indirect(E.pipe(std::string("moe_gu_mm_") + moe_tname(wg) + "_l" + std::to_string(lpr_g),
                                      32 * lpr_g, 16), &p, sizeof(p), E.o_ind, true, true);

        dmm_push d{};
        d.Wq = wd.q; d.Ws = wd.s; d.Wh = wd.h; d.Wg = M.iq1s_grid; d.ACT = E.b_actq; d.MO = E.b_mo;
        d.CNT = E.b_cnt; d.OFF = E.b_off; d.LIST = E.b_list; d.TILES = E.b_tiles;
        d.es_q = wd.es_q; d.es_s = wd.es_s; d.es_h = wd.es_h; d.ESC = wd.exp_scale; d.SLOT = slot_dn;
        d.K = wd.K; d.M = wd.M; d.blk_row = wd.blk_row; d.astride = blob(wd.K);
        push_dispatch_indirect(E.pipe(std::string("moe_down_mm_") + moe_tname(wd) + "_l" + std::to_string(lpr_d) +
                                      "_r" + std::to_string(R_ROWS), MV_WG, 16), &d, sizeof(d), E.o_ind + 12, true, false);
    }

    // Tree MoE post-conv + residual -> out
    {
        conv_res_tree_push cp{};
        cp.MO = E.b_mo; cp.Y = out; cp.RES = E.b_F;
        cp.PLANES = planes_buf.addr; cp.META = meta_addr; cp.CW = L.ffn_post_conv; cp.WTS = E.b_wts;
        cp.M = Emb; cp.n_used = (uint32_t) hp.n_expert_used; cp.ntok = (uint32_t) n_rows;
        cp.ring = engine::RING; cp.chan_off = 4352u;
        push_dispatch(E.pipe("conv_res_tree_p0", 256, 16), &cp, sizeof(cp), (Emb + 255) / 256, (uint32_t) n_rows);
        push_dispatch(E.pipe("conv_res_tree_p1", 256, 16), &cp, sizeof(cp), (Emb + 255) / 256, (uint32_t) n_rows);
    }
    return out;
}

void twodsd_runner::advance_nodes(const std::vector<int> & node_ids,
                                  const std::vector<int> & loops,
                                  bool need_logits,
                                  std::vector<int> & out_readout_rows,
                                  std::vector<int32_t> & out_argmax,
                                  std::vector<float> * out_logits) {
    const int n_active = (int) node_ids.size();
    if (n_active == 0) die("twodsd_runner::advance_nodes: empty batch");
    if ((int) loops.size() != n_active) die("twodsd_runner::advance_nodes: loops size mismatch");
    if (n_active > MAX_NODES) die("twodsd_runner::advance_nodes: n_active %d > MAX_NODES", n_active);
    if (M.experts_unloaded()) M.reload_experts(true);

    const double t0 = now_s();
    idx_cursor = 0;

    const int S = hp.loop_start, Eend = hp.loop_end;
    const uint32_t Emb = (uint32_t) hp.n_embd;

    // 1. Classify active rows into fresh (depth==0), later (depth>0), and readout (new_depth in readout_depths)
    std::vector<node_info *> active_ptrs(n_active);
    std::vector<uint32_t> active_slots(n_active);
    std::vector<uint32_t> fresh_slots;
    std::vector<int> fresh_rows;
    std::vector<uint32_t> later_idx;
    std::vector<uint32_t> later_slots;
    std::vector<uint32_t> core_feat_dst(n_active);
    std::vector<int> ro_rows;
    std::vector<uint32_t> ro_slots;
    std::vector<uint32_t> coda_feat_dst;

    uint32_t max_pos_fresh = 0, max_pos_active = 0, max_pos_ro = 0;
    const uint32_t sink_base = (uint32_t) readout_depths.size() * MAX_NODES;

    for (int i = 0; i < n_active; ++i) {
        auto it = nodes.find(node_ids[i]);
        if (it == nodes.end()) die("twodsd_runner::advance_nodes: unknown node %d", node_ids[i]);
        node_info & ni = it->second;
        if (ni.depth != loops[i])
            die("twodsd_runner::advance_nodes: node %d depth %d != loop %d", node_ids[i], ni.depth, loops[i]);
        if (ni.depth >= R)
            die("twodsd_runner::advance_nodes: node %d already at R=%d", node_ids[i], R);

        active_ptrs[i] = &ni;
        active_slots[i] = (uint32_t) ni.slot;
        max_pos_active = std::max(max_pos_active, (uint32_t) ni.pos);

        if (ni.depth == 0) {
            fresh_rows.push_back(i);
            fresh_slots.push_back((uint32_t) ni.slot);
            max_pos_fresh = std::max(max_pos_fresh, (uint32_t) ni.pos);
        } else {
            later_idx.push_back((uint32_t) i);
            later_slots.push_back((uint32_t) ni.slot);
        }

        const int new_depth = ni.depth + 1;
        const int ro_idx = depth_to_ro_idx[new_depth];
        if (ro_idx >= 0) {
            core_feat_dst[i] = (uint32_t) (ro_idx * MAX_NODES + ni.slot);
            ro_rows.push_back(i);
            ro_slots.push_back((uint32_t) ni.slot);
            coda_feat_dst.push_back((uint32_t) (ro_idx * MAX_NODES + ni.slot));
            max_pos_ro = std::max(max_pos_ro, (uint32_t) ni.pos);
        } else {
            core_feat_dst[i] = sink_base + (uint32_t) i;
        }
    }

    const int n_fresh = (int) fresh_rows.size();
    const int n_later = (int) later_idx.size();
    const int n_ro = (int) ro_rows.size();

    // 2. Embed fresh tokens on host into E.h_emb
    for (int f = 0; f < n_fresh; ++f) {
        M.embed(active_ptrs[fresh_rows[f]]->token, (float *) E.h_emb + (size_t) f * Emb);
    }

    // 3. Populate per-layer RowMeta on host
    for (int ip = 0; ip < S; ++ip) {
        for (int f = 0; f < n_fresh; ++f) build_row_meta(ip, f, *active_ptrs[fresh_rows[f]], plane_id(ip, 0));
    }
    for (int ip = S; ip < Eend; ++ip) {
        for (int i = 0; i < n_active; ++i) build_row_meta(ip, i, *active_ptrs[i], plane_id(ip, loops[i] + 1));
    }
    for (int ip = Eend; ip < hp.n_layer; ++ip) {
        for (int r = 0; r < n_ro; ++r) {
            const int i = ro_rows[r];
            build_row_meta(ip, r, *active_ptrs[i], plane_id(ip, loops[i] + 1));
        }
    }

    // 4. Upload index arrays on host
    const uint64_t idx_fresh_slots = upload_u32_vec(fresh_slots);
    std::vector<uint64_t> idx_fresh_feat(readout_depths.size(), 0ul);
    if (feat_dim > 0 && n_fresh > 0) {
        for (size_t d = 0; d < readout_depths.size(); ++d) {
            std::vector<uint32_t> tmp(n_fresh);
            for (int f = 0; f < n_fresh; ++f) tmp[f] = (uint32_t) (d * MAX_NODES + fresh_slots[f]);
            idx_fresh_feat[d] = upload_u32_vec(tmp);
        }
    }
    const uint64_t idx_active_slots = upload_u32_vec(active_slots);
    const uint64_t idx_later_idx = upload_u32_vec(later_idx);
    const uint64_t idx_later_slots = upload_u32_vec(later_slots);
    const uint64_t idx_core_feat = (feat_dim > 0) ? upload_u32_vec(core_feat_dst) : 0ul;
    const uint64_t idx_ro_slots = upload_u32_vec(ro_slots);
    const uint64_t idx_coda_feat = (feat_dim > 0) ? upload_u32_vec(coda_feat_dst) : 0ul;

    auto meta_of = [&](int ip) -> uint64_t {
        return b_row_meta + (uint64_t) ip * MAX_NODES * META_STRIDE * 4;
    };
    auto next_buf = [&](uint64_t avoid) { return avoid == E.b_A ? E.b_B : E.b_A; };

    E.begin_cb();

    // ---- Stage A: Prelude (fresh rows only) ----------------------------------------------------
    if (n_fresh > 0) {
        scatter_f32(E.b_emb, b_node_b0, idx_fresh_slots, Emb, (uint32_t) n_fresh, Emb, 0u, Emb, 0u);
        std::vector<uint64_t> blocks;
        uint64_t cur = E.b_emb;
        later_ctx no_later{};
        for (int ip = 0; ip < S; ++ip) {
            if (feat_dim > 0 && tap_of_layer[ip] >= 0) {
                for (size_t d = 0; d < readout_depths.size(); ++d) {
                    scatter_f32(cur, b_node_feat, idx_fresh_feat[d], Emb, (uint32_t) n_fresh,
                                Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_of_layer[ip] * Emb);
                }
            }
            const uint64_t out = (ip + 1 == S) ? E.b_h6 : next_buf(cur);
            cur = tree_layer(ip, n_fresh, meta_of(ip), max_pos_fresh, cur, out, blocks, no_later);
        }
        scatter_f32(cur, b_node_pre, idx_fresh_slots, Emb, (uint32_t) n_fresh, Emb, 0u, Emb, 0u);
    }

    // ---- Stage B: Mixed-pass Core (all active rows) --------------------------------------------
    {
        gather_f32(b_node_b0, b_work_b0, idx_active_slots, Emb, (uint32_t) n_active, Emb, 0u, Emb, 0u);
        gather_f32(b_node_pre, b_work_pre, idx_active_slots, Emb, (uint32_t) n_active, Emb, 0u, Emb, 0u);
        later_ctx lctx{};
        lctx.n_later = n_later;
        if (n_later > 0) {
            lctx.b_idx = idx_later_idx;
            lctx.b_h12 = b_later_h12;
            lctx.b_o17 = b_later_o17;
            gather_f32(b_node_h12, b_later_h12, idx_later_slots, Emb, (uint32_t) n_later, Emb, 0u, Emb, 0u);
            gather_f32(b_node_o17, b_later_o17, idx_later_slots, Emb, (uint32_t) n_later, Emb, 0u, Emb, 0u);
        }

        std::vector<uint64_t> blocks = {b_work_b0};
        uint64_t cur = b_work_pre;
        for (int ip = S; ip < Eend; ++ip) {
            if (feat_dim > 0 && tap_of_layer[ip] >= 0) {
                scatter_f32(cur, b_node_feat, idx_core_feat, Emb, (uint32_t) n_active,
                            Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_of_layer[ip] * Emb);
            }
            uint64_t out;
            if (ip + 1 == Eend) out = b_work_o17;
            else if ((ip + 1) % hp.block_size == 0) out = b_work_h12;
            else out = next_buf(cur);
            cur = tree_layer(ip, n_active, meta_of(ip), max_pos_active, cur, out, blocks, lctx);
        }
        scatter_f32(b_work_h12, b_node_h12, idx_active_slots, Emb, (uint32_t) n_active, Emb, 0u, Emb, 0u);
        scatter_f32(b_work_o17, b_node_o17, idx_active_slots, Emb, (uint32_t) n_active, Emb, 0u, Emb, 0u);
    }

    // ---- Stage C: Mixed-depth Coda + LM head readout (readout rows only) -----------------------
    out_readout_rows = ro_rows;
    out_argmax.resize(n_ro);
    if (need_logits && out_logits) out_logits->resize((size_t) n_ro * hp.n_vocab);

    if (n_ro > 0) {
        gather_f32(b_node_b0, b_work_b0, idx_ro_slots, Emb, (uint32_t) n_ro, Emb, 0u, Emb, 0u);
        gather_f32(b_node_pre, b_work_pre, idx_ro_slots, Emb, (uint32_t) n_ro, Emb, 0u, Emb, 0u);
        gather_f32(b_node_h12, b_work_h12, idx_ro_slots, Emb, (uint32_t) n_ro, Emb, 0u, Emb, 0u);
        gather_f32(b_node_o17, b_work_o17, idx_ro_slots, Emb, (uint32_t) n_ro, Emb, 0u, Emb, 0u);

        std::vector<uint64_t> blocks = {b_work_b0, b_work_pre, b_work_h12};
        uint64_t cur = b_work_o17;
        later_ctx no_later{};
        for (int ip = Eend; ip < hp.n_layer; ++ip) {
            if (feat_dim > 0 && tap_of_layer[ip] >= 0) {
                scatter_f32(cur, b_node_feat, idx_coda_feat, Emb, (uint32_t) n_ro,
                            Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_of_layer[ip] * Emb);
            }
            cur = tree_layer(ip, n_ro, meta_of(ip), max_pos_ro, cur, next_buf(cur), blocks, no_later);
        }

        E.ntok = n_ro;
        std::vector<uint64_t> st = blocks;
        st.push_back(cur);
        E.mix(st, M.output_res_query, 1, E.b_fin, &M.output_norm, 0, E.b_finq);
        if (feat_dim > 0 && final_feature) {
            scatter_f32(E.b_fin, b_node_feat, idx_coda_feat, Emb, (uint32_t) n_ro,
                        Emb, 0u, (uint32_t) feat_dim, (uint32_t) final_tap_idx * Emb);
        }

        run_lm_head(n_ro, need_logits, out_logits);
    }

    if (E.cb != VK_NULL_HANDLE) E.flush_cb();

    for (int i = 0; i < n_active; ++i) active_ptrs[i]->depth++;
    for (int r = 0; r < n_ro; ++r) out_argmax[r] = (int32_t) h_argmax[r];

    timing.advance_s += now_s() - t0;
    timing.advance_calls++;
    timing.advance_cells += n_active;
}

void twodsd_runner::run_lm_head(int n_ro, bool need_logits, std::vector<float> * out_logits) {
    const uint32_t Emb = (uint32_t) hp.n_embd;
    const bool copy_logits = (need_logits && out_logits != nullptr);
    if (copy_logits && !logits_host_buf.buf) {
        logits_host_buf = vk.alloc((size_t) LOGIT_CHUNK * hp.n_vocab * 4, "2dsd logits host", /*host_read=*/true);
    }
    for (int c0 = 0; c0 < n_ro; c0 += LOGIT_CHUNK) {
        const int cn = std::min(LOGIT_CHUNK, n_ro - c0);
        if (cn > engine::NT && vk.has_coopmat) {
            E.ntok = cn;
            E.to_f16(E.b_fin + (uint64_t) c0 * Emb * 4, (uint32_t) cn * Emb, E.b_x16);
            E.xmx_dense(M.output, E.b_x16, Emb, 0, (uint32_t) hp.n_vocab, logits_buf.addr, (uint32_t) hp.n_vocab, 0, true);
        } else {
            const uint64_t x = E.b_finq + (uint64_t) c0 * blob(Emb);
            const uint64_t X[3] = {x, x, x};
            engine::mvq_epi e;
            e.rows = (uint32_t) hp.n_vocab;
            E.mvq(M.output, X, blob(Emb), (uint32_t) hp.n_vocab, (uint32_t) hp.n_vocab,
                  logits_buf.addr, (uint32_t) hp.n_vocab, 0, /*epi=*/0, e, cn);
        }
        // Softcap (30*tanh(v/30)) is strictly monotonic: skip in-place tanh+writeback on greedy decode.
        argmax_push ap{logits_buf.addr, argmax_buf.addr + (uint64_t) c0 * 4,
                       (uint32_t) cn, (uint32_t) hp.n_vocab, copy_logits ? hp.softcap : 0.0f, 0u};
        push_dispatch(E.pipe("tree_softcap_argmax", 256, 16), &ap, sizeof(ap), (uint32_t) cn);

        if (copy_logits) {
            vk.barrier_full(E.cb);
            VkBufferCopy rc{0, 0, (VkDeviceSize) cn * hp.n_vocab * 4};
            vkCmdCopyBuffer(E.cb, logits_buf.buf, logits_host_buf.buf, 1, &rc);
            E.flush_cb();
            memcpy(out_logits->data() + (size_t) c0 * hp.n_vocab, logits_host_buf.host, (size_t) cn * hp.n_vocab * 4);
            if (c0 + cn < n_ro) E.begin_cb();
        }
    }
}

void twodsd_runner::advance_full(const std::vector<int> & node_ids,
                                 bool need_logits,
                                 std::vector<int32_t> & out_argmax,
                                 std::vector<float> * out_logits) {
    const int n_active = (int) node_ids.size();
    if (n_active == 0) die("twodsd_runner::advance_full: empty batch");
    if (n_active > MAX_NODES) die("twodsd_runner::advance_full: n_active %d > MAX_NODES", n_active);
    if (readout_depths.size() != 1 || readout_depths[0] != R)
        die("twodsd_runner::advance_full: requires readout_depths == {R}");
    if (M.experts_unloaded()) M.reload_experts(true);

    const double t0 = now_s();
    idx_cursor = 0;

    const int S = hp.loop_start, Eend = hp.loop_end;
    const int n_slots = hp.n_slots();
    const uint32_t Emb = (uint32_t) hp.n_embd;
    const int r_ro_idx = depth_to_ro_idx[R];

    std::vector<node_info *> active_ptrs(n_active);
    std::vector<uint32_t> feat_dst(n_active);
    uint32_t max_pos = 0;

    for (int i = 0; i < n_active; ++i) {
        auto it = nodes.find(node_ids[i]);
        if (it == nodes.end()) die("twodsd_runner::advance_full: unknown node %d", node_ids[i]);
        node_info & ni = it->second;
        if (ni.depth != 0) die("twodsd_runner::advance_full: node %d depth %d != 0", node_ids[i], ni.depth);
        active_ptrs[i] = &ni;
        feat_dst[i] = (uint32_t) (r_ro_idx * MAX_NODES + ni.slot);
        max_pos = std::max(max_pos, (uint32_t) ni.pos);
    }

    // 1. Embed all tokens on host into E.h_emb
    for (int i = 0; i < n_active; ++i) {
        M.embed(active_ptrs[i]->token, (float *) E.h_emb + (size_t) i * Emb);
    }

    // 2. Build RowMeta once per active row (slot 0) and replicate across slots 1..n_slots-1 (only plane id differs)
    for (int i = 0; i < n_active; ++i) {
        build_row_meta(0, i, *active_ptrs[i], 0);
        const uint32_t * src = h_row_meta + (size_t) i * META_STRIDE;
        const size_t copy_bytes = (size_t) (8u + src[7]) * 4;
        for (int s = 1; s < n_slots; ++s) {
            uint32_t * dst = h_row_meta + ((size_t) s * MAX_NODES + i) * META_STRIDE;
            memcpy(dst, src, copy_bytes);
            dst[2] = (uint32_t) s;
        }
    }

    const uint64_t idx_feat = (feat_dim > 0) ? upload_u32_vec(feat_dst) : 0ul;
    auto meta_of = [&](int slot) -> uint64_t {
        return b_row_meta + (uint64_t) slot * MAX_NODES * META_STRIDE * 4;
    };
    auto next_buf = [&](uint64_t avoid) { return avoid == E.b_A ? E.b_B : E.b_A; };

    E.begin_cb();

    // ---- Stage A: Prelude (layers 0..S-1) ------------------------------------------------------
    std::vector<uint64_t> blocks;
    uint64_t cur = E.b_emb;
    later_ctx no_later{};
    for (int ip = 0; ip < S; ++ip) {
        if (feat_dim > 0 && tap_of_layer[ip] >= 0) {
            scatter_f32(cur, b_node_feat, idx_feat, Emb, (uint32_t) n_active,
                        Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_of_layer[ip] * Emb);
        }
        const uint64_t out = (ip + 1 == S) ? E.b_h6 : next_buf(cur);
        cur = tree_layer(ip, n_active, meta_of(plane_id(ip, 0)), max_pos, cur, out, blocks, no_later);
    }
    const uint64_t prelude = cur;
    const std::vector<uint64_t> prelude_blocks = blocks;

    // ---- Stage B: Core passes 0..R-1 (ping-pong h12/o17 in work/later buffers, zero copies) ----
    const uint64_t h12_buf[2] = {b_work_h12, b_later_h12};
    const uint64_t o17_buf[2] = {b_work_o17, b_later_o17};
    for (int pass = 0; pass < R; ++pass) {
        const int depth = pass + 1;
        blocks = prelude_blocks;
        cur = prelude;
        later_ctx lctx{};
        if (pass > 0) {
            lctx.n_later = n_active;
            lctx.b_h12 = h12_buf[(pass - 1) & 1];
            lctx.b_o17 = o17_buf[(pass - 1) & 1];
        }
        for (int ip = S; ip < Eend; ++ip) {
            if (depth == R && feat_dim > 0 && tap_of_layer[ip] >= 0) {
                scatter_f32(cur, b_node_feat, idx_feat, Emb, (uint32_t) n_active,
                            Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_of_layer[ip] * Emb);
            }
            uint64_t out;
            if (ip + 1 == Eend) out = o17_buf[pass & 1];
            else if ((ip + 1) % hp.block_size == 0) out = h12_buf[pass & 1];
            else out = next_buf(cur);
            cur = tree_layer(ip, n_active, meta_of(plane_id(ip, depth)), max_pos, cur, out, blocks, lctx);
        }
    }

    // ---- Stage C: Coda (layers Eend..n_layer-1) + LM head + argmax -----------------------------
    for (int ip = Eend; ip < hp.n_layer; ++ip) {
        if (feat_dim > 0 && tap_of_layer[ip] >= 0) {
            scatter_f32(cur, b_node_feat, idx_feat, Emb, (uint32_t) n_active,
                        Emb, 0u, (uint32_t) feat_dim, (uint32_t) tap_of_layer[ip] * Emb);
        }
        cur = tree_layer(ip, n_active, meta_of(plane_id(ip, R)), max_pos, cur, next_buf(cur), blocks, no_later);
    }

    E.ntok = n_active;
    std::vector<uint64_t> st = blocks;
    st.push_back(cur);
    E.mix(st, M.output_res_query, 1, E.b_fin, &M.output_norm, 0, E.b_finq);
    if (feat_dim > 0 && final_feature) {
        scatter_f32(E.b_fin, b_node_feat, idx_feat, Emb, (uint32_t) n_active,
                    Emb, 0u, (uint32_t) feat_dim, (uint32_t) final_tap_idx * Emb);
    }

    out_argmax.resize(n_active);
    if (need_logits && out_logits) out_logits->resize((size_t) n_active * hp.n_vocab);
    run_lm_head(n_active, need_logits, out_logits);
    if (E.cb != VK_NULL_HANDLE) E.flush_cb();

    for (int i = 0; i < n_active; ++i) active_ptrs[i]->depth = R;
    for (int i = 0; i < n_active; ++i) out_argmax[i] = (int32_t) h_argmax[i];

    timing.advance_s += now_s() - t0;
    timing.advance_calls += R;
    timing.advance_cells += n_active * R;
}
