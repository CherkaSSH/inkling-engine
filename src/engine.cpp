#include "engine.h"
#include "util.h"

#include <cmath>

struct shader_blob { const char * name; const uint32_t * code; size_t size; };
#include "shader_registry.inc"

// push-constant blocks, mirroring the GLSL declarations
struct mv_push {   // mvq.comp and mv.comp (router)
    uint64_t Wq, Ws, Wh, Wg, X0, X1, X2, Y, E0, E1, E2, E3;
    uint32_t K, M, b1, b2, xstride, ystride, blk_row, yoff, pos0, chan_off, ring, blockstart;
    float cap;
    uint32_t ntok, ring_stride, nwg;
};
struct gu_push {
    uint64_t Wq, Ws, Wh, Wg, X, ACT, IDS, es_q, es_s, es_h, ESC, SLOT;
    uint32_t K, n_ff, blk_row, n_used;
    float beta, lb;
    uint32_t xstride, astride;
};
struct down_push {
    uint64_t Wq, Ws, Wh, Wg, ACT, IDS, WTS, Y, es_q, es_s, es_h, RING, CW, RES, ESC, SLOT;
    uint32_t K, M, blk_row, n_used, ntok, pos0, ring, ring_stride, chan_off, astride, pad1, pad2;
};
struct mix_push {
    uint64_t S[6]; uint64_t Q, O; uint64_t NW[4]; uint64_t INV, OQ;
    uint32_t s_stride, o_stride, o_qstride, pad0;
};
struct ctrl_push {
    uint64_t W, CUR, MSG, G, OUT, INVC, INVM;
    uint32_t cur_cs, cur_ts, cbase, out_cs, out_ts, n, rank, invc_cs, invc_ts, ntok, pad1, pad2;
};
struct prep_push {
    uint64_t QKV, KC, VC, RING, KCONV, VCONV, QCLIP, RCLIP, QOUT, ROUT;
    uint32_t pos0, ntok, cells, ring, full, pad0;
    float alpha, inv_floor, qk_clip, rel_clip;
};
struct attn_push {
    uint64_t Q, R, QKV, KC, VC, RELB, PART;
    uint32_t pos0, ntok, cells, window, extent, nsplit, pad0, pad1;
    float scale, pad2;
};
struct comb_push { uint64_t PART, QKV, OUT, OUTQ; uint32_t nsplit, pad; };
struct router_mm_push { uint64_t W, X, Y; uint32_t K, M, blk_row, ntok, xstride; };
struct topk_push { uint64_t LOGITS, BIAS, IDS, WTS; uint32_t n_expert; float scale; };
struct router_push {
    uint64_t W, X, Y, BIAS, IDS, WTS, COUNTER;
    uint32_t K, M, blk_row, ntok, xstride, nwg;
    float scale, pad;
};
struct route_push { uint64_t IDS, CNT, OFF, LIST, TILES, IND; uint32_t n_entries, n_expert, n_gu_blk, n_dn_blk; };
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
struct xmx_push {   // mm_xmx.comp
    uint64_t Wq, Ws, Wh, Wg, X, Y;
    uint32_t K, M, blk_row, ntok, xstride, ystride, yoff, r_begin;
};
struct conv_push {  // moe_combine.comp
    uint64_t MO, Y, RES, RING, CW, WTS;
    uint32_t M, n_used, ntok, pos0, ring, ring_stride, chan_off, pad;
};

static constexpr uint32_t QKV_STRIDE = 8664, CONV_CH = 6656;
static constexpr uint32_t MV_WG = 64;    // matvec workgroup size
static constexpr uint32_t R_ROWS = 2;    // rows per lane group

// int8 activation blob bytes for K elements: K quants + K/16 (scale, sum) pairs
static constexpr uint32_t blob(uint32_t K) { return K + K / 2; }

static const char * tname(uint32_t t) {
    switch (t) {
        case T_Q4_K: return "Q4_K"; case T_Q6_K: return "Q6_K"; case T_Q8_0: return "Q8_0"; case T_Q5_0: return "Q5_0";
        case T_Q2_0: return "Q2_0"; case T_IQ1_S: return "IQ1_S"; case T_NVFP4: return "NVFP4";
        case T_BF16: return "BF16"; case T_F16: return "F16";
    }
    die("no kernel for type %u", t);
}
static const char * moe_tname(const gpu_mat & w) {
    if (w.raw_layout && w.type == T_Q8_0) return "Q8_0_RAW";
    return tname(w.type);
}
// elements per integer-dot unit (shaders/quantq.glsl)
static uint32_t unit_of(uint32_t t) {
    switch (t) {
        case T_Q4_K: case T_Q8_0: case T_Q5_0: return 32;
        case T_Q6_K: case T_Q2_0: case T_IQ1_S: case T_NVFP4: case T_BF16: case T_F16: return 16;
    }
    die("no integer-dot kernel for type %u", t);
}
// lanes per row: keep ~6-12 units per lane and an even split
static uint32_t lpr_for(uint32_t t, uint32_t K) {
    const uint32_t units = K / unit_of(t);
    if (units % 8 == 0 && units >= 48) return 8;      // measured best for Q4_K/Q6_K/IQ1_S at K=2304..3072
    if (units % 16 == 0) return 16;
    return 4;
}
static std::string mvq_name(uint32_t t, int nt, int epi, uint32_t lpr, uint32_t r) {
    return std::string("mvq_") + tname(t) + "_n" + std::to_string(nt) + "_e" + std::to_string(epi) + "_l" + std::to_string(lpr) +
           "_r" + std::to_string(r);
}

engine::engine(model & m, vk_context & vk_, int n_ctx_, kv_type kv_, bool verbose)
    : n_ctx(n_ctx_), kv(kv_), M(m), vk(vk_), hp(m.hp) {
    const int n_slots = hp.n_slots();
    const size_t E = hp.n_embd, T = MAX_T;
    swa_cells = hp.n_swa + MAX_T;

    // activations
    size_t off = 0;
    auto take = [&](size_t bytes) { size_t o = off; off += (bytes + 255) & ~size_t(255); return o; };
    const size_t V = T * E * 4;   // one f32 vector per token
    size_t o_emb = take(V), o_A = take(V), o_B = take(V), o_F = take(V), o_h6 = take(V);
    size_t o_h12a = take(V), o_h12b = take(V), o_o17a = take(V), o_o17b = take(V);
    size_t o_mix = take(3 * V), o_msg = take(4 * V), o_ctl = take(3 * V), o_g = take(T * 4 * 64 * 4);
    size_t o_xn = take(3 * V), o_moe_xn = take(V), o_inv = take(T * 16 * 4);
    size_t o_moe_in = take(V), o_moe_ctl = take(V), o_qkv = take(T * QKV_STRIDE * 4), o_q = take(T * 3072 * 4);
    // attention partials: decode uses up to NSPLIT_MAX splits for <= NT tokens, batches use one split
    size_t o_r = take(T * 384 * 4), o_attn = take(T * 3072 * 4);
    size_t o_part = take(std::max<size_t>(NT * NSPLIT_MAX, T) * 24 * 130 * 4);
    size_t o_logit = take(T * 128 * 4), o_ids = take(T * 8 * 4), o_wts = take(T * 8 * 4), o_counter = take(64);
    size_t o_fin = take(V);
    size_t o_xnq = take(T * 3 * blob(E)), o_moeq = take(T * blob(E)), o_attnq = take(T * blob(3072));
    size_t o_actq = take(T * 8 * blob(hp.n_ff_exp)), o_finq = take(T * blob(E));
    size_t o_x16 = take(T * std::max<size_t>(3 * E, 3072) * 2);   // f16 activations for the XMX matmuls
    size_t o_act16 = take(T * 8 * hp.n_ff_exp * 2);               // f16 MoE intermediate activations for XMX
    size_t o_cnt = take(hp.n_expert * 4), o_off = take(hp.n_expert * 4), o_list = take(T * 8 * 4);
    size_t o_tiles = take((T * 8 / 32 + hp.n_expert + 16) * 4);
    o_ind = take(64);
    size_t o_mo = take(T * 8 * V / T);
    act = vk.alloc(off, "activations");
    memset(act.host, 0, off);
    const uint64_t a = act.addr;
    b_emb = a + o_emb; b_A = a + o_A; b_B = a + o_B; b_F = a + o_F; b_h6 = a + o_h6;
    b_h12[0] = a + o_h12a; b_h12[1] = a + o_h12b; b_out17[0] = a + o_o17a; b_out17[1] = a + o_o17b;
    b_mix = a + o_mix; b_msg = a + o_msg; b_ctl = a + o_ctl; b_g = a + o_g; b_moe_in = a + o_moe_in; b_moe_ctl = a + o_moe_ctl;
    b_xn = a + o_xn; b_moe_xn = a + o_moe_xn;
    b_inv_mix = a + o_inv; b_inv_msg = b_inv_mix + T * 4 * 4; b_inv_ffn = b_inv_msg + T * 4 * 4;
    b_qkv = a + o_qkv; b_q = a + o_q; b_r = a + o_r; b_attn = a + o_attn; b_part = a + o_part;
    b_logit = a + o_logit; b_ids = a + o_ids; b_wts = a + o_wts; b_counter = a + o_counter; b_fin = a + o_fin;
    b_xnq = a + o_xnq; b_moeq = a + o_moeq; b_attnq = a + o_attnq; b_actq = a + o_actq; b_finq = a + o_finq;
    b_x16 = a + o_x16; b_act16 = a + o_act16;
    b_cnt = a + o_cnt; b_off = a + o_off; b_list = a + o_list; b_tiles = a + o_tiles; b_ind = a + o_ind; b_mo = a + o_mo;
    h_emb = act.host + o_emb;

    // KV cache and conv rings, per cache slot (one buffer per slot keeps long contexts under maxBufferSize).
    // Row = one kv head of one cell: f16 = 256 B; TurboQuant = codes (64 / 48 B) + f32 scale in a scale plane
    const size_t codes = kv == kv_type::f16 ? hp.head_dim * 2 : kv == kv_type::tq4 ? 64 : 48;
    const size_t scale = kv == kv_type::f16 ? 0 : 4;
    size_t kv_bytes = 0;
    slot_swa.resize(n_slots);
    cells.resize(n_slots);
    conv = vk.alloc((size_t) n_slots * RING * CONV_CH * 4, "conv state");
    for (int s = 0; s < n_slots; ++s) {
        const int p = s < hp.n_layer ? s : hp.loop_start + (s - hp.n_layer) % (hp.loop_end - hp.loop_start);
        slot_swa[s] = hp.is_swa[p];
        cells[s] = slot_swa[s] ? swa_cells : n_ctx;
        const size_t rows = (size_t) cells[s] * hp.n_head_kv;
        const size_t plane = (rows * (codes + scale) + 255) & ~size_t(255);
        kv_bufs.push_back(vk.alloc(2 * plane, "kv cache"));
        kv_bytes += 2 * plane;
        k_cache.push_back(kv_bufs.back().addr);
        v_cache.push_back(kv_bufs.back().addr + plane);
        ring.push_back(conv.addr + (size_t) s * RING * CONV_CH * 4);
    }
    out_logits = vk.alloc(NT * (size_t) hp.n_vocab_padded * 4, "logits", true);
    if (M.has_streamed()) {
        ids_host = vk.alloc((size_t) MAX_T * hp.n_expert_used * 4, "moe ids host", true);
        slot_tbl = vk.alloc((size_t) 2 * hp.n_expert * 8, "moe slot table");
        if (const char * v = getenv("INKLING_PREFETCH_K")) prefetch_k = std::clamp(atoi(v), 0, 16);
        if (const char * v = getenv("INKLING_PREFETCH_MAX")) prefetch_max = std::clamp(atoi(v), 0, 16);
        if (const char * v = getenv("INKLING_PREFETCH_RES")) prefetch_res = atoi(v) != 0;
        if (const char * v = getenv("INKLING_PREFETCH_MIX")) prefetch_mix = atoi(v) != 0;
    }
    if (verbose)
        fprintf(stderr, "engine: ctx %d, kv cache %s %.0f MiB, conv state %.0f MiB, activations %.0f MiB\n", n_ctx,
                kv_name(kv), kv_bytes / 1048576.0, conv.size / 1048576.0, act.size / 1048576.0);
}

engine::~engine() {
    for (auto & [k, p] : pipes) {
        vkDestroyPipeline(vk.dev, p.pipe, nullptr);
        vkDestroyPipelineLayout(vk.dev, p.layout, nullptr);
    }
    vk.free(act);
    for (auto & b : kv_bufs) vk.free(b);
    vk.free(conv);
    vk.free(out_logits);
    if (ids_host.buf) vk.free(ids_host);
    if (slot_tbl.buf) vk.free(slot_tbl);
    if (taps_buf.buf) vk.free(taps_buf);
    for (auto & b : saved) vk.free(b);
}

void engine::enable_taps() {
    if (!taps_buf.buf) taps_buf = vk.alloc((size_t) 4 * MAX_T * hp.n_embd * 4, "dspark taps");
}

size_t engine::state_bytes() const {
    size_t bytes = conv.size;
    for (size_t s = 0; s < kv_bufs.size(); ++s)
        if (slot_swa[s]) bytes += kv_bufs[s].size;
    return bytes;
}

void engine::copy_state(int slot, bool save) {
    if ((int) saved.size() <= slot) saved.resize(slot + 1);
    vk_buffer & dst = saved[slot];
    if (!dst.buf) dst = vk.alloc(state_bytes(), "prompt-cache checkpoint");
    std::vector<const vk_buffer *> parts{&conv};
    for (size_t s = 0; s < kv_bufs.size(); ++s)
        if (slot_swa[s]) parts.push_back(&kv_bufs[s]);
    VkCommandBuffer c = vk.begin();
    VkDeviceSize off = 0;
    for (auto * b : parts) {
        const VkBufferCopy r{save ? 0 : off, save ? off : 0, b->size};
        vkCmdCopyBuffer(c, save ? b->buf : dst.buf, save ? dst.buf : b->buf, 1, &r);
        off += b->size;
    }
    vk.end(c);
    vk.submit_wait(c);
    vk.free_cmd(c);
}

void engine::save_state(int slot) { copy_state(slot, true); }
void engine::load_state(int slot) { copy_state(slot, false); }

const vk_pipeline & engine::pipe(const std::string & name, uint32_t wg, uint32_t subgroup, std::vector<uint32_t> extra) {
    std::string key = name + "/" + std::to_string(wg);
    for (auto v : extra) key += "," + std::to_string(v);
    auto it = pipes.find(key);
    if (it != pipes.end()) return it->second;
    for (const auto & b : shader_blobs) {
        if (name == b.name) {
            vk_spec spec;
            if (wg > 0) spec.values.push_back(wg);
            spec.values.insert(spec.values.end(), extra.begin(), extra.end());
            return pipes.emplace(key, vk.pipeline(b.name, b.code, b.size, 192, spec, subgroup)).first->second;
        }
    }
    die("shader %s not built", name.c_str());
}

void engine::begin_cb() {
    cb = vk.begin();
    ts_names.clear();
    if (profile || M.has_streamed()) vk.timestamp(cb, 0, profile ? 4096u : 2u);
    t_rec0 = now_s();
}

void engine::flush_cb() {
    const bool ts_pair = !profile && M.has_streamed();
    if (ts_pair) vk.timestamp(cb, 1);
    vk.end(cb);
    const double t_end = now_s();
    if (M.has_active_prefetch()) {
        vk.submit(cb);
        while (true) {
            M.poll_prefetch();
            const uint64_t timeout_ns = M.has_active_prefetch() ? 50000ull : UINT64_MAX;
            if (vk.wait_timeout(timeout_ns)) break;
        }
        M.poll_prefetch();
    } else {
        vk.submit_wait(cb);
    }
    M.on_gpu_idle();
    const double t_done = now_s();
    timing.record += t_end - t_rec0;
    const double gpu_wall = t_done - t_end;
    timing.gpu += gpu_wall;
    timing.syncs++;
    if (ts_pair) {
        const double exec_s = vk.read_timestamps(2)[1] * 1e-3;
        timing.gpu_exec += exec_s;
        timing.gpu_sync += std::max(0.0, gpu_wall - exec_s);
    }
    vk.free_cmd(cb);
    cb = VK_NULL_HANDLE;
    if (profile && !ts_names.empty()) {
        auto ms = vk.read_timestamps((uint32_t) ts_names.size() + 1);
        for (size_t i = 0; i < ts_names.size(); ++i) prof.emplace_back(ts_names[i], ms[i + 1] - ms[i]);
        ts_names.clear();
    }
}

void engine::dispatch(const vk_pipeline & p, const void * push, uint32_t gx, uint32_t gy, uint32_t gz, bool barrier) {
    vk.dispatch(cb, p, push, gx, gy, gz);
    if (profile) {
        ts_names.push_back(p.name);
        vk.barrier(cb);
        vk.timestamp(cb, (uint32_t) ts_names.size());
    } else if (barrier) {
        vk.barrier(cb);
    }
}

void engine::dispatch_indirect(const vk_pipeline & p, const void * push, VkDeviceSize ind_off, bool barrier, bool pre_barrier) {
    if (pre_barrier) vk.barrier_full(cb);   // the indirect arguments were written by an earlier dispatch
    vk.dispatch_indirect(cb, p, push, act.buf, ind_off);
    if (profile) {
        ts_names.push_back(p.name);
        vk.barrier(cb);
        vk.timestamp(cb, (uint32_t) ts_names.size());
    } else if (barrier) {
        vk.barrier(cb);
    }
}

void engine::mix(const std::vector<uint64_t> & states, uint64_t query, int nq, uint64_t out, const uint64_t * nw,
                 uint64_t inv, uint64_t outq, bool barrier) {
    if (states.size() > 6) die("mix: too many states");
    mix_push p{};
    for (size_t i = 0; i < states.size(); ++i) p.S[i] = states[i];
    for (int q = 0; q < nq; ++q) p.NW[q] = nw ? nw[q] : 0;
    p.Q = query; p.O = out; p.INV = inv; p.OQ = outq;
    p.s_stride = hp.n_embd; p.o_stride = nq * hp.n_embd; p.o_qstride = hp.n_embd;
    dispatch(pipe("mix", 576, 16, {(uint32_t) states.size(), (uint32_t) nq}), &p, ntok, 1, 1, barrier);
}

// RMSNorm (weighted) of n vectors src[q] (token stride s_stride floats) into out[t][q][n_embd] (+ int8 blobs)
void engine::norm(const uint64_t * src, uint32_t s_stride, const uint64_t * nw, int n, uint64_t out, uint64_t outq) {
    mix_push p{};
    for (int q = 0; q < n; ++q) { p.S[q] = src[q]; p.NW[q] = nw[q]; }
    p.O = out; p.OQ = outq; p.s_stride = s_stride; p.o_stride = n * hp.n_embd; p.o_qstride = hp.n_embd;
    dispatch(pipe("norm", 576, 16, {1, (uint32_t) n}), &p, ntok);
}

// batched dense matmul on XMX: Y[t][yoff + r] = W[r] . X[t] for rows [r_begin, r_end), f16 X with stride xstride halves
void engine::xmx_dense(const gpu_mat & w, uint64_t X, uint32_t xstride, uint32_t r_begin, uint32_t r_end, uint64_t Y,
                       uint32_t ystride, uint32_t yoff, bool barrier) {
    xmx_push p{};
    p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid; p.X = X; p.Y = Y;
    p.K = w.K; p.M = r_end; p.blk_row = w.blk_row; p.ntok = ntok; p.xstride = xstride; p.ystride = ystride; p.yoff = yoff;
    p.r_begin = r_begin;
    dispatch(pipe(std::string("mm_dense_") + tname(w.type), 256, 8), &p, (ntok + 127) / 128, (r_end - r_begin + 63) / 64, 1, barrier);
}

// f16 copy of n f32 values (n a multiple of 8) for the XMX matmul's activation loads
void engine::to_f16(uint64_t X, uint32_t n, uint64_t Y) {
    struct { uint64_t X, Y; uint32_t n8, pad; } p{X, Y, n / 8, 0};
    dispatch(pipe("to_f16", 256, 16), &p, (n / 8 + 255) / 256);
}

// batched short conv (+ residual) over raw sums of n_used per-token slices of MO (weighted by WTS if set)
void engine::conv_res(uint64_t mo, uint32_t n_used, uint64_t wts, uint64_t res, uint64_t ring_slot, uint64_t conv_w,
                      uint32_t chan_off, uint64_t Y) {
    conv_push c{};
    c.MO = mo; c.Y = Y; c.RES = res; c.RING = ring_slot; c.CW = conv_w; c.WTS = wts;
    c.M = hp.n_embd; c.n_used = n_used; c.ntok = ntok; c.pos0 = (uint32_t) pos; c.ring = RING; c.ring_stride = CONV_CH;
    c.chan_off = chan_off;
    dispatch(pipe("moe_combine", 256, 32), &c, (hp.n_embd + 31) / 32, (ntok + 31) / 32);
}

void engine::mvq(const gpu_mat & w, const uint64_t X[3], uint32_t xstride, uint32_t b1, uint32_t b2, uint64_t Y,
                 uint32_t ystride, uint32_t yoff, int epi, const mvq_epi & e, int n, bool barrier) {
    mv_push p{};
    p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid;
    p.X0 = X[0]; p.X1 = X[1]; p.X2 = X[2];
    p.Y = Y; p.K = w.K; p.M = e.rows ? e.rows : w.M; p.b1 = b1; p.b2 = b2;
    p.xstride = xstride; p.ystride = ystride; p.blk_row = w.blk_row; p.yoff = yoff; p.ntok = n;
    p.E0 = e.ring; p.E1 = e.conv_w; p.E2 = e.res; p.pos0 = (uint32_t) pos; p.chan_off = e.chan_off; p.ring = RING;
    p.ring_stride = CONV_CH; p.blockstart = e.blockstart; p.cap = hp.softcap;
    const uint32_t r = n == 1 ? R_ROWS : 1u;
    const uint32_t lpr = lpr_for(w.type, w.K), rows = MV_WG / lpr * r;
    dispatch(pipe(mvq_name(w.type, n == 1 ? 1 : NT, epi, lpr, r), MV_WG, 16), &p, (p.M + rows - 1) / rows, 1, 1, barrier);
}

// one transformer layer in cache slot `slot` (physical weights ip). Returns the output buffer.
uint64_t engine::layer(int slot, int ip, uint64_t in, uint64_t out, std::vector<uint64_t> & blocks,
                       const std::vector<uint64_t> * bank, uint64_t bank_out, int next_ip) {
    const auto & L = M.layers[ip];
    const bool swa = hp.is_swa[ip];
    const uint32_t E = hp.n_embd;
    const int nt = ntok == 1 ? 1 : NT;
    const uint32_t pos0 = (uint32_t) pos;

    // ---- attention inputs: depth mix (+ loop controllers), normalized, as int8 blobs -----------
    uint64_t nw[3];
    if (swa) nw[0] = nw[1] = nw[2] = L.attn_norm;
    else { nw[0] = L.q_norm; nw[1] = L.k_norm; nw[2] = L.v_norm; }
    const int nin = swa && !bank ? 1 : 3;   // distinct attention inputs
    const uint64_t xnq = ntok <= NT ? b_xnq : 0;
    if (!bank) {
        if (L.attn_res_query) {
            std::vector<uint64_t> st = blocks;
            st.push_back(in);
            if (L.attn_res_nq != nin) die("layer %d: unexpected attn_res_query width", ip);
            mix(st, L.attn_res_query, nin, b_xn, nw, 0, xnq);
        } else {
            const uint64_t src[3] = {in, in, in};
            norm(src, E, nw, nin, b_xn, xnq);
        }
    } else {
        std::vector<uint64_t> st = blocks;
        st.push_back(in);
        mix(st, L.attn_res_query, L.attn_res_nq, b_mix, nullptr, b_inv_mix, 0, false);
        std::vector<uint64_t> bs = *bank;
        bs.push_back(bank_out);
        mix(bs, L.msg_query, 4, b_msg, nullptr, b_inv_msg);
        // q, k, v controllers: cur = mixed input j, msg = b_msg[t][j]
        ctrl_push c{};
        c.W = L.ctrl; c.CUR = b_mix; c.MSG = b_msg; c.G = b_g; c.OUT = b_ctl; c.INVC = b_inv_mix; c.INVM = b_inv_msg;
        c.cur_cs = L.attn_res_nq == 3 ? E : 0; c.cur_ts = L.attn_res_nq * E; c.cbase = 0;
        c.invc_cs = L.attn_res_nq == 3 ? 1 : 0; c.invc_ts = L.attn_res_nq;
        c.out_cs = E; c.out_ts = 3 * E; c.n = E; c.rank = hp.gate_rank; c.ntok = ntok;
        if (ntok > NT) {
            const uint32_t ttiles = (ntok + 63) / 64;
            dispatch(pipe("ctrl_down_xmx", 256, 16), &c, ttiles, 3, 1);
            dispatch(pipe("ctrl_apply_xmx", 256, 16), &c, ttiles, E / 32, 3);
        } else {
            const uint32_t tt = ntok == 1 ? 1 : 8, tiles = (ntok + tt - 1) / tt;   // ctrl.comp TT
            dispatch(pipe("ctrl_down_t" + std::to_string(tt), 64, 16), &c, hp.gate_rank, 3, tiles);
            dispatch(pipe("ctrl_apply_t" + std::to_string(tt), 256, 16), &c, (E + 255) / 256, 3, tiles);
        }
        const uint64_t src[3] = {b_ctl, b_ctl + E * 4, b_ctl + 2 * E * 4};
        norm(src, 3 * E, nw, 3, b_xn, xnq);
    }
    uint64_t X[3];
    for (int j = 0; j < 3; ++j) X[j] = b_xnq + (nin == 3 ? j : 0) * blob(E);

    // ---- fused projections ----------------------------------------------------------------------
    if (ntok <= NT) {   // DP4A matvec, rows pick their input segment
        for (size_t gi = 0; gi < L.attn_in.size(); ++gi) {
            const auto & g = L.attn_in[gi];
            mvq(g.w, X, nin * blob(E), g.b1, g.b2, b_qkv, QKV_STRIDE, g.yoff, 0, {}, ntok, gi + 1 == L.attn_in.size());
        }
    } else {            // XMX matmul on f16 activations, one dispatch per input segment
        to_f16(b_xn, ntok * nin * E, b_x16);
        for (const auto & g : L.attn_in) {
            if (nin == 1) {
                xmx_dense(g.w, b_x16, E, 0, g.w.M, b_qkv, QKV_STRIDE, g.yoff, false);
            } else {
                const uint32_t bounds[4] = {0, g.b1, g.b2, g.w.M};
                for (int s = 0; s < 3; ++s) {
                    if (bounds[s] == bounds[s + 1]) continue;
                    xmx_dense(g.w, b_x16 + s * E * 2, nin * E, bounds[s], bounds[s + 1], b_qkv, QKV_STRIDE, g.yoff, false);
                }
            }
        }
        vk.barrier(cb);
    }

    // ---- conv / clip / cache write -------------------------------------------------------------
    {
        prep_push p{};
        p.QKV = b_qkv; p.KC = k_cache[slot]; p.VC = v_cache[slot]; p.RING = ring[slot];
        p.KCONV = L.k_conv; p.VCONV = L.v_conv; p.QCLIP = L.q_clip; p.RCLIP = L.rel_clip;
        p.QOUT = b_q; p.ROUT = b_r;
        p.pos0 = pos0; p.ntok = ntok; p.cells = cells[slot]; p.ring = RING; p.full = swa ? 0 : 1;
        p.alpha = hp.log_alpha; p.inv_floor = 1.0f / hp.log_floor; p.qk_clip = hp.qk_clip; p.rel_clip = hp.rel_clip;
        dispatch(pipe(std::string("attn_prep_") + kv_name(kv), 128, 32), &p, 41, (ntok + 15) / 16);
    }
    // ---- attention ---------------------------------------------------------------------------
    const bool attn_xmx = (kv == kv_type::f16 && ntok > NT);
    if (attn_xmx) {
        struct {
            uint64_t Q, R, QKV, KC, VC, RELB, OUT16;
            uint32_t pos0, ntok, cells, window;
            uint32_t extent, pad0;
            float scale, pad1;
        } p{b_q, b_r, b_qkv, k_cache[slot], v_cache[slot], L.rel_bias, b_x16,
            pos0, (uint32_t) ntok, cells[slot], swa ? (uint32_t) hp.n_swa : 0u,
            (uint32_t) hp.n_rel_extent, 0u, 1.0f / sqrtf((float) hp.head_dim), 0.0f};
        dispatch(pipe("attn_prefill_f16", 256, 8), &p, hp.n_head, (ntok + 31) / 32);
    } else {
        uint32_t n = pos0 + ntok;
        if (swa && n > (uint32_t) hp.n_swa) n = hp.n_swa;
        uint32_t nsplit = ntok > NT ? 1 : std::min<uint32_t>(NSPLIT_MAX, std::max<uint32_t>(1, (n + 127) / 128));
        attn_push p{};
        p.Q = b_q; p.R = b_r; p.QKV = b_qkv; p.KC = k_cache[slot]; p.VC = v_cache[slot]; p.RELB = L.rel_bias; p.PART = b_part;
        p.pos0 = pos0; p.ntok = ntok; p.cells = cells[slot]; p.window = swa ? hp.n_swa : 0; p.extent = hp.n_rel_extent;
        p.nsplit = nsplit; p.scale = 1.0f / sqrtf((float) hp.head_dim);
        dispatch(pipe(std::string("attn_") + kv_name(kv), 128, 16), &p, hp.n_head_kv, nsplit, ntok);

        comb_push c{};
        c.PART = b_part; c.QKV = b_qkv; c.OUT = b_attn; c.OUTQ = b_attnq; c.nsplit = nsplit;
        dispatch(pipe(std::string("attn_combine_") + kv_name(kv), 128, 32), &c, hp.n_head, ntok);
    }
    // ---- output projection + post-conv + residual (or new block) -------------------------------
    const bool block_start = ip % hp.block_size == 0;
    if (ntok <= NT) {
        const uint64_t Xa[3] = {b_attnq, b_attnq, b_attnq};
        mvq_epi e;
        e.ring = ring[slot]; e.conv_w = L.attn_post_conv; e.res = in; e.chan_off = 2048; e.blockstart = block_start;
        mvq(L.wo, Xa, blob(3072), L.wo.M, L.wo.M, b_F, E, 0, 2, e, ntok);
    } else {            // XMX matmul to raw outputs, then the short conv + residual
        if (!attn_xmx) to_f16(b_attn, ntok * 3072, b_x16);
        xmx_dense(L.wo, b_x16, 3072, 0, L.wo.M, b_mo, E, 0, true);
        conv_res(b_mo, 1, 0, block_start ? 0 : in, ring[slot], L.attn_post_conv, 2048, b_F);
    }
    if (block_start) blocks.push_back(in);

    // ---- MoE ----------------------------------------------------------------------------------
    const uint64_t moeq = ntok <= 16 ? b_moeq : 0;
    {
        std::vector<uint64_t> st = blocks;
        st.push_back(b_F);
        if (!bank) mix(st, L.ffn_res_query, 1, b_moe_xn, &L.ffn_norm, 0, moeq);
        else mix(st, L.ffn_res_query, 1, b_moe_in, nullptr, b_inv_ffn);
    }
    if (bank) {
        ctrl_push c{};
        c.W = L.ctrl; c.CUR = b_moe_in; c.MSG = b_msg; c.G = b_g; c.OUT = b_moe_ctl; c.INVC = b_inv_ffn; c.INVM = b_inv_msg;
        c.cur_cs = 0; c.cur_ts = E; c.cbase = 3; c.out_cs = 0; c.out_ts = E; c.n = E; c.rank = hp.gate_rank;
        c.invc_cs = 0; c.invc_ts = 1; c.ntok = ntok;
        if (ntok > NT) {
            const uint32_t ttiles = (ntok + 63) / 64;
            dispatch(pipe("ctrl_down_xmx", 256, 16), &c, ttiles, 1, 1);
            dispatch(pipe("ctrl_apply_xmx", 256, 16), &c, ttiles, E / 32, 1);
        } else {
            const uint32_t tt = ntok == 1 ? 1 : 8, tiles = (ntok + tt - 1) / tt;
            dispatch(pipe("ctrl_down_t" + std::to_string(tt), 64, 16), &c, hp.gate_rank, 1, tiles);
            dispatch(pipe("ctrl_apply_t" + std::to_string(tt), 256, 16), &c, (E + 255) / 256, 1, tiles);
        }
        norm(&b_moe_ctl, E, &L.ffn_norm, 1, b_moe_xn, moeq);
    }
    if (ntok <= NT) {   // router (f32 weights and input, as the reference); its last workgroup does the top-k
        router_push p{};
        p.W = L.router.q; p.X = b_moe_xn; p.Y = b_logit; p.BIAS = L.probs_b; p.IDS = b_ids; p.WTS = b_wts; p.COUNTER = b_counter;
        p.K = L.router.K; p.M = L.router.M; p.blk_row = L.router.blk_row; p.ntok = ntok; p.xstride = E;
        p.scale = hp.expert_scale;
        // one 16-lane group per workgroup (2 rows): 64 workgroups keep the 1.2 MB of router weights streaming
        p.nwg = (L.router.M + 1) / 2;
        dispatch(pipe("router_n" + std::to_string(nt), nt == 1 ? 16 : 32, 16), &p, p.nwg);
    } else {            // batch: (row tile, token tile) workgroups, then a per-token top-k
        router_mm_push p{L.router.q, b_moe_xn, b_logit, L.router.K, L.router.M, L.router.blk_row, (uint32_t) ntok, E};
        dispatch(pipe("router_mm", 64, 16), &p, L.router.M / 8, (ntok + NT - 1) / NT);
        topk_push k{b_logit, L.probs_b, b_ids, b_wts, (uint32_t) hp.n_expert, hp.expert_scale};
        dispatch(pipe("topk", 32, 32), &k, ntok);
    }
    const auto & wg = L.gate_up;
    const auto & wd = L.down;
    const uint32_t lpr_g = lpr_for(wg.type, wg.K), lpr_d = lpr_for(wd.type, wd.K);
    const uint32_t n_ff = wg.M / 2;

    if (ntok > 16) {
        route_push r{b_ids, b_cnt, b_off, b_list, b_tiles, b_ind,
                     (uint32_t) ntok * hp.n_expert_used, (uint32_t) hp.n_expert, n_ff / 32, (wd.M + 63) / 64};
        dispatch(pipe("moe_route", 256, 32), &r, 1, 1, 1, false);
        to_f16(b_moe_xn, ntok * E, b_x16);
    } else if (ntok > 1) {
        const uint32_t rows = MV_WG / lpr_d * R_ROWS;
        const uint32_t n_dn_blk = (wd.M + rows - 1) / rows;
        route_push r{b_ids, b_cnt, b_off, b_list, b_tiles, b_ind,
                     (uint32_t) ntok * hp.n_expert_used, (uint32_t) hp.n_expert, n_ff / 32, n_dn_blk};
        dispatch(pipe("moe_route", 256, 32), &r, 1, 1, 1, false);
    }

    const bool do_prefetch = (ntok == 1 && prefetch_k > 0 && next_ip >= 0 && M.layers[next_ip].gate_up.streamed);
    auto dispatch_spec_router = [&](int target_ip) {
        const auto & TL = M.layers[target_ip];
        uint64_t x_addr = b_moe_xn;
        if (prefetch_mix) {
            std::vector<uint64_t> st = blocks;
            st.push_back(b_F);
            mix(st, TL.ffn_res_query, 1, b_mix, &TL.ffn_norm);
            x_addr = b_mix;
        }
        router_push rp{};
        rp.W = TL.router.q; rp.X = x_addr; rp.Y = b_logit + 512;
        rp.BIAS = TL.probs_b; rp.IDS = b_ids + 64; rp.WTS = b_wts + 64; rp.COUNTER = b_counter;
        rp.K = TL.router.K; rp.M = TL.router.M; rp.blk_row = TL.router.blk_row; rp.ntok = 1; rp.xstride = E;
        rp.scale = hp.expert_scale; rp.nwg = (TL.router.M + 1) / 2;
        dispatch(pipe("router_n1", 16, 16), &rp, rp.nwg);
    };
    auto issue_prefetch = [&](int target_ip) {
        const float * plg = (const float *) (ids_host.host + 64);
        const auto & pb = M.layers[target_ip].probs_b_cpu;
        std::pair<float, uint32_t> sc[128];
        const int ne = hp.n_expert;
        for (int e = 0; e < ne; ++e) {
            const float p = 1.0f / (1.0f + expf(-plg[e]));
            sc[e] = {p + pb[e], (uint32_t) e};
        }
        int eff_k = prefetch_k;
        if (stream_tail_skip > 0) eff_k = std::min(eff_k, std::max(1, hp.n_expert_used - stream_tail_skip));
        const int k = std::min(eff_k, ne);
        std::partial_sort(sc, sc + k, sc + ne, [](const auto & a, const auto & b) { return a.first > b.first; });
        uint32_t pred[16];
        for (int i = 0; i < k; ++i) pred[i] = sc[i].second;
        M.prefetch_experts(target_ip, pred, k, prefetch_max);
    };

    const bool do_approx = (ntok == 1 && (stream_tail_skip > 0 || stream_standin > 0.0f));
    uint64_t slot_gu = 0, slot_dn = 0;
    if (wg.streamed) {
        if (do_prefetch) dispatch_spec_router(next_ip);
        vk.barrier_full(cb);
        VkBufferCopy rs[4];
        uint32_t n_rs = 0;
        rs[n_rs++] = {b_ids - act.addr, 0, (VkDeviceSize) ntok * hp.n_expert_used * 4};
        if (do_approx) rs[n_rs++] = {b_wts - act.addr, 32, (VkDeviceSize) hp.n_expert_used * 4};
        if (do_prefetch) rs[n_rs++] = {b_logit + 512 - act.addr, 64, (VkDeviceSize) hp.n_expert * 4};
        if (do_approx && stream_standin > 0.0f) rs[n_rs++] = {b_logit - act.addr, 576, (VkDeviceSize) hp.n_expert * 4};
        vkCmdCopyBuffer(cb, act.buf, ids_host.buf, n_rs, rs);
        flush_cb();
        const double ts0 = now_s();
        uint16_t cnt[128]{};
        uint32_t uniq[128];
        int n_uniq = 0;
        if (do_approx) {
            M.poll_prefetch();
            const int nu = hp.n_expert_used;
            const int ne = hp.n_expert;
            uint32_t ids_loc[16];
            float wts_loc[16];
            memcpy(ids_loc, ids_host.host, (size_t) nu * 4);
            memcpy(wts_loc, ids_host.host + 32, (size_t) nu * 4);
            bool modified = false;
            bool used[128]{};
            for (int k = 0; k < nu; ++k) if (ids_loc[k] < (uint32_t) ne) used[ids_loc[k]] = true;

            // 1. Strata-HotRod resident stand-in substitution (when router_weight * gap <= stream_standin)
            if (stream_standin > 0.0f) {
                static const int gap_mode = []() { const char * v = getenv("INKLING_STANDIN_GAP"); return v ? atoi(v) : 0; }();
                static const int rewt_mode = []() { const char * v = getenv("INKLING_STANDIN_REWT"); return v ? atoi(v) : 0; }();
                const float * lg = (const float *) (ids_host.host + 576);
                const auto & pb = L.probs_b_cpu;
                float prob[128], sel[128];
                for (int e = 0; e < ne; ++e) {
                    prob[e] = 1.0f / (1.0f + expf(-lg[e]));
                    sel[e] = prob[e] + pb[e];
                }
                const float inv_scale = hp.expert_scale > 0.0f ? (1.0f / hp.expert_scale) : 1.0f;
                bool sub_any = false;
                for (int k = 0; k < nu; ++k) {
                    const uint32_t e = ids_loc[k];
                    if (e >= (uint32_t) ne || M.is_expert_cached(ip, e)) continue;
                    int best_r = -1;
                    float best_sel = -1e30f;
                    for (int r = 0; r < ne; ++r) {
                        if (!used[r] && M.is_expert_ready(ip, (uint32_t) r) && sel[r] > best_sel) {
                            best_sel = sel[r];
                            best_r = r;
                        }
                    }
                    if (best_r >= 0) {
                        const float rw = wts_loc[k] * inv_scale;
                        const float gap = gap_mode == 1 ? std::max(0.0f, sel[e] - sel[best_r])
                                                        : std::max(0.0f, lg[e] - lg[best_r]);
                        if (rw * gap <= stream_standin) {
                            used[e] = false;
                            used[best_r] = true;
                            ids_loc[k] = (uint32_t) best_r;
                            modified = true;
                            sub_any = true;
                            ++M.moe_stats.standins;
                        }
                    }
                }
                if (sub_any && rewt_mode != 0) {
                    float wsum = 0.0f;
                    for (int k = 0; k < nu; ++k) wsum += prob[ids_loc[k]];
                    if (wsum > 1e-12f) {
                        const float inv = hp.expert_scale / wsum;
                        for (int k = 0; k < nu; ++k) wts_loc[k] = prob[ids_loc[k]] * inv;
                    }
                }
            }

            // 2. Tail skipping: skip non-resident experts at router ranks [nu - K, nu)
            if (stream_tail_skip > 0) {
                static const int renorm = []() { const char * v = getenv("INKLING_TAIL_RENORM"); return v ? atoi(v) : 1; }();
                const int first_skip = std::max(1, nu - stream_tail_skip);
                int n_sk = 0;
                for (int k = first_skip; k < nu; ++k) {
                    const uint32_t e = ids_loc[k];
                    if (e < (uint32_t) ne && !M.is_expert_cached(ip, e)) {
                        ids_loc[k] = ids_loc[0];
                        wts_loc[k] = 0.0f;
                        modified = true;
                        ++n_sk;
                        ++M.moe_stats.skipped;
                    }
                }
                if (n_sk > 0 && renorm != 0) {
                    float wsum = 0.0f;
                    for (int k = 0; k < nu; ++k) wsum += wts_loc[k];
                    if (wsum > 1e-12f) {
                        const float scale = hp.expert_scale / wsum;
                        for (int k = 0; k < nu; ++k) wts_loc[k] *= scale;
                    }
                }
            }

            if (modified) {
                memcpy(act.host + (b_ids - act.addr), ids_loc, (size_t) nu * 4);
                memcpy(act.host + (b_wts - act.addr), wts_loc, (size_t) nu * 4);
            }
            for (int k = 0; k < nu; ++k) {
                if (k > 0 && wts_loc[k] == 0.0f) continue;   // skipped tail slot
                const uint32_t e = ids_loc[k];
                if (e < (uint32_t) ne) {
                    if (cnt[e] == 0) uniq[n_uniq++] = e;
                    cnt[e]++;
                }
            }
        } else {
            const uint32_t * ids = (const uint32_t *) ids_host.host;
            const int n_entries = ntok * hp.n_expert_used;
            for (int i = 0; i < n_entries; ++i) {
                const uint32_t e = ids[i];
                if (e < (uint32_t) hp.n_expert) {
                    if (cnt[e] == 0) uniq[n_uniq++] = e;
                    cnt[e]++;
                }
            }
        }
        M.ensure_experts(ip, uniq, n_uniq, cnt, ntok, (uint64_t *) slot_tbl.host, (uint64_t *) slot_tbl.host + hp.n_expert);
        if (do_prefetch) issue_prefetch(next_ip);
        timing.stream += now_s() - ts0;
        slot_gu = slot_tbl.addr;
        slot_dn = slot_tbl.addr + (uint64_t) hp.n_expert * 8;
        begin_cb();
    } else if (do_prefetch && prefetch_res) {
        dispatch_spec_router(next_ip);
        vk.barrier_full(cb);
        VkBufferCopy r1{b_logit + 512 - act.addr, 64, (VkDeviceSize) hp.n_expert * 4};
        vkCmdCopyBuffer(cb, act.buf, ids_host.buf, 1, &r1);
        flush_cb();
        const double ts0 = now_s();
        issue_prefetch(next_ip);
        timing.stream += now_s() - ts0;
        begin_cb();
    }

    if (ntok == 1) {    // single token: stream the 8 active experts directly
        gu_push p{};
        p.Wq = wg.q; p.Ws = wg.s; p.Wh = wg.h; p.Wg = M.iq1s_grid; p.X = b_moeq; p.ACT = b_actq; p.IDS = b_ids;
        p.es_q = wg.es_q; p.es_s = wg.es_s; p.es_h = wg.es_h; p.ESC = wg.exp_scale; p.SLOT = slot_gu;
        p.K = wg.K; p.n_ff = n_ff; p.blk_row = wg.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = blob(E); p.astride = blob(n_ff);
        dispatch(pipe(std::string("moe_gu_") + moe_tname(wg) + "_l" + std::to_string(lpr_g), 16 * lpr_g, 16), &p, n_ff / 32,
                 hp.n_expert_used, ntok);

        down_push d{};
        d.Wq = wd.q; d.Ws = wd.s; d.Wh = wd.h; d.Wg = M.iq1s_grid; d.ACT = b_actq; d.IDS = b_ids; d.WTS = b_wts; d.Y = out;
        d.es_q = wd.es_q; d.es_s = wd.es_s; d.es_h = wd.es_h; d.RING = ring[slot]; d.CW = L.ffn_post_conv; d.RES = b_F;
        d.ESC = wd.exp_scale; d.SLOT = slot_dn;
        d.K = wd.K; d.M = wd.M; d.blk_row = wd.blk_row; d.n_used = hp.n_expert_used; d.ntok = ntok; d.pos0 = pos0;
        d.ring = RING; d.ring_stride = CONV_CH; d.chan_off = 4352; d.astride = blob(wd.K);
        const uint32_t rpw = 16 / lpr_d * R_ROWS;
        dispatch(pipe(std::string("moe_down_") + moe_tname(wd) + "_n" + std::to_string(nt) + "_l" + std::to_string(lpr_d) + "_r" +
                          std::to_string(R_ROWS), 128, 16),
                 &d, (wd.M + rpw - 1) / rpw);
    } else if (ntok > 16) {  // XMX MoE grouped by expert: 64-entry tile worklist + indirect dispatch
        guxmx_push p{};
        p.Wq = wg.q; p.Ws = wg.s; p.Wh = wg.h; p.Wg = M.iq1s_grid; p.X16 = b_x16; p.ACT16 = b_act16;
        p.CNT = b_cnt; p.OFF = b_off; p.LIST = b_list; p.TILES = b_tiles;
        p.es_q = wg.es_q; p.es_s = wg.es_s; p.es_h = wg.es_h; p.ESC = wg.exp_scale; p.SLOT = slot_gu;
        p.K = wg.K; p.n_ff = n_ff; p.blk_row = wg.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = E; p.astride = n_ff;
        dispatch_indirect(pipe(std::string("moe_gu_xmx_") + moe_tname(wg), 512, 16), &p, o_ind);

        dnxmx_push d{};
        d.Wq = wd.q; d.Ws = wd.s; d.Wh = wd.h; d.Wg = M.iq1s_grid; d.ACT16 = b_act16; d.MO = b_mo;
        d.CNT = b_cnt; d.OFF = b_off; d.LIST = b_list; d.TILES = b_tiles;
        d.es_q = wd.es_q; d.es_s = wd.es_s; d.es_h = wd.es_h; d.ESC = wd.exp_scale; d.SLOT = slot_dn;
        d.K = wd.K; d.M = wd.M; d.blk_row = wd.blk_row; d.astride = wd.K;
        dispatch_indirect(pipe(std::string("moe_down_xmx_") + moe_tname(wd), 512, 16), &d, o_ind + 12, true, false);
        conv_res(b_mo, hp.n_expert_used, b_wts, b_F, ring[slot], L.ffn_post_conv, 4352, out);
    } else {             // small batch (2..16): DP4A grouped by expert via indirect active-expert dispatch
        gumm_push p{};
        p.Wq = wg.q; p.Ws = wg.s; p.Wh = wg.h; p.Wg = M.iq1s_grid; p.X = b_moeq; p.ACT = b_actq;
        p.CNT = b_cnt; p.OFF = b_off; p.LIST = b_list; p.TILES = b_tiles;
        p.es_q = wg.es_q; p.es_s = wg.es_s; p.es_h = wg.es_h; p.ESC = wg.exp_scale; p.SLOT = slot_gu;
        p.K = wg.K; p.n_ff = n_ff; p.blk_row = wg.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = blob(E); p.astride = blob(n_ff);
        dispatch_indirect(pipe(std::string("moe_gu_mm_") + moe_tname(wg) + "_l" + std::to_string(lpr_g), 32 * lpr_g, 16), &p, o_ind);

        dmm_push d{};
        d.Wq = wd.q; d.Ws = wd.s; d.Wh = wd.h; d.Wg = M.iq1s_grid; d.ACT = b_actq; d.MO = b_mo;
        d.CNT = b_cnt; d.OFF = b_off; d.LIST = b_list; d.TILES = b_tiles;
        d.es_q = wd.es_q; d.es_s = wd.es_s; d.es_h = wd.es_h; d.ESC = wd.exp_scale; d.SLOT = slot_dn;
        d.K = wd.K; d.M = wd.M; d.blk_row = wd.blk_row; d.astride = blob(wd.K);
        const auto & dp = pipe(std::string("moe_down_mm_") + moe_tname(wd) + "_l" + std::to_string(lpr_d) + "_r" + std::to_string(R_ROWS),
                               MV_WG, 16);
        dispatch_indirect(dp, &d, o_ind + 12, true, false);
        conv_res(b_mo, hp.n_expert_used, b_wts, b_F, ring[slot], L.ffn_post_conv, 4352, out);
    }
    return out;
}

void engine::output(uint64_t cur, const std::vector<uint64_t> & blocks, bool all_logits) {
    std::vector<uint64_t> st = blocks;
    st.push_back(cur);
    mix(st, M.output_res_query, 1, b_fin, &M.output_norm, 0, b_finq);
    if (taps_buf.buf) {
        VkBufferCopy r{b_fin - act.addr, (VkDeviceSize) 3 * MAX_T * hp.n_embd * 4, (VkDeviceSize) ntok * hp.n_embd * 4};
        vk.barrier_full(cb);
        vkCmdCopyBuffer(cb, act.buf, taps_buf.buf, 1, &r);
    }
    const int first = all_logits ? 0 : ntok - 1;
    const uint64_t x = b_finq + (uint64_t) first * blob(hp.n_embd);
    const uint64_t X[3] = {x, x, x};
    mvq_epi e;
    e.rows = hp.n_vocab;   // padded vocabulary rows are skipped
    mvq(M.output, X, blob(hp.n_embd), hp.n_vocab, hp.n_vocab, out_logits.addr, hp.n_vocab, 0, hp.softcap > 0 ? 1 : 0, e,
        ntok - first);
}

const float * engine::forward(const int32_t * toks, int n, bool all_logits) {
    if (n < 1 || n > MAX_T) die("forward: 1..%d tokens per call", MAX_T);
    if (all_logits && n > NT) die("forward: all_logits needs <= %d tokens", NT);
    if (pos + n > n_ctx) die("context full (%d)", n_ctx);
    if (M.experts_unloaded()) M.reload_experts(true);
    ntok = n;
    const double t0 = now_s();
    for (int t = 0; t < n; ++t) M.embed(toks[t], (float *) h_emb + (size_t) t * hp.n_embd);
    timing.embed += now_s() - t0;

    begin_cb();

    auto tap_copy = [&](int tap_idx, uint64_t src_addr) {
        if (!taps_buf.buf) return;
        VkBufferCopy r{src_addr - act.addr, (VkDeviceSize) tap_idx * MAX_T * hp.n_embd * 4, (VkDeviceSize) ntok * hp.n_embd * 4};
        vk.barrier_full(cb);
        vkCmdCopyBuffer(cb, act.buf, taps_buf.buf, 1, &r);
        vk.barrier_full(cb);
    };

    std::vector<uint64_t> blocks;
    uint64_t cur = b_emb;
    auto next_buf = [&](uint64_t avoid) { return avoid == b_A ? b_B : b_A; };
    const int S = hp.loop_start, Eend = hp.loop_end, P = hp.n_passes;
    int visit = 0;
    // prelude
    for (int ip = 0; ip < S; ++ip) {
        if (visit == 5) tap_copy(0, cur);
        ++visit;
        const uint64_t out = (ip + 1 == S) ? b_h6 : next_buf(cur);
        const int next_ip = (ip + 1 < hp.n_layer) ? ip + 1 : -1;
        cur = layer(ip, ip, cur, out, blocks, nullptr, 0, next_ip);
    }
    const uint64_t prelude = cur;
    const std::vector<uint64_t> prelude_blocks = blocks;
    std::vector<uint64_t> bank;
    uint64_t bank_out = 0;
    for (int pass = 0; pass < P; ++pass) {
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = S; ip < Eend; ++ip) {
            if (visit == 23) tap_copy(1, cur);
            else if (visit == 41) tap_copy(2, cur);
            ++visit;
            const int slot = pass == 0 ? ip : hp.n_layer + (pass - 1) * (Eend - S) + (ip - S);
            uint64_t out;
            if (ip + 1 == Eend) out = b_out17[pass & 1];
            else if ((ip + 1) % hp.block_size == 0) out = b_h12[pass & 1];
            else out = next_buf(cur);
            const int next_ip = (ip + 1 < Eend) ? ip + 1 : (pass + 1 == P && Eend < hp.n_layer ? Eend : -1);
            cur = layer(slot, ip, cur, out, blocks, pass > 0 ? &bank : nullptr, bank_out, next_ip);
        }
    }
    for (int ip = Eend; ip < hp.n_layer; ++ip) {
        ++visit;
        const int next_ip = (ip + 1 < hp.n_layer) ? ip + 1 : -1;
        cur = layer(ip, ip, cur, next_buf(cur), blocks, nullptr, 0, next_ip);
    }
    output(cur, blocks, all_logits);

    flush_cb();
    timing.calls++;
    pos += n;
    return (const float *) out_logits.host;
}

const float * engine::prefill(const std::vector<int32_t> & toks, const std::function<void(int, int)> & on_chunk) {
    const float * lg = nullptr;
    for (size_t i = 0; i < toks.size(); i += ubatch) {
        const int p0 = pos;
        const int n = (int) std::min<size_t>(ubatch, toks.size() - i);
        lg = forward(toks.data() + i, n, false);
        if (on_chunk) on_chunk(p0, n);
    }
    return lg;
}

// isolated kernel timing on real weights (development aid): sweeps launch shapes per kernel
void engine::kbench() {
    const int32_t tok = 0;
    forward(&tok, 1, false);            // fills ids/activations
    ntok = 1;
    const auto & L = M.layers[6];
    if (L.gate_up.streamed) die("kbench requires resident layer 6");
    auto run = [&](const char * label, const std::string & name, uint32_t wg, const void * push, uint32_t gx, uint32_t gy, double bytes) {
        const int reps = 20;
        cb = vk.begin();
        vk.timestamp(cb, 0);
        const auto & p = pipe(name, wg, 16);
        for (int i = 0; i < reps; ++i) { vk.dispatch(cb, p, push, gx, gy, 1); vk.barrier(cb); }
        vk.timestamp(cb, 1);
        vk.end(cb);
        vk.submit_wait(cb);
        vk.free_cmd(cb);
        cb = VK_NULL_HANDLE;
        const double ms = vk.read_timestamps(2)[1] / reps;
        printf("%-10s %-30s wg %4u: %8.1f us  %6.1f GB/s\n", label, name.c_str(), wg, ms * 1e3, bytes / (ms * 1e-3) / 1e9);
    };
    {   // MoE gate/up, 8 experts
        const auto & w = L.gate_up;
        gu_push p{};
        p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid; p.X = b_moeq; p.ACT = b_actq; p.IDS = b_ids;
        p.es_q = w.es_q; p.es_s = w.es_s; p.es_h = w.es_h; p.ESC = w.exp_scale;
        p.K = w.K; p.n_ff = w.M / 2; p.blk_row = w.blk_row; p.n_used = hp.n_expert_used;
        p.beta = hp.situ_beta; p.lb = hp.situ_lb; p.xstride = blob(hp.n_embd); p.astride = blob(p.n_ff);
        const double bytes = 8.0 * (w.es_q + w.es_s + w.es_h);
        for (uint32_t lpr : {4u, 8u, 16u})
            run("moe_gu", std::string("moe_gu_") + tname(w.type) + "_l" + std::to_string(lpr), 16 * lpr, &p, p.n_ff / 32, 8, bytes);
    }
    {   // MoE down, 8 experts
        const auto & w = L.down;
        down_push p{};
        p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid; p.ACT = b_actq; p.IDS = b_ids; p.WTS = b_wts; p.Y = b_A;
        p.es_q = w.es_q; p.es_s = w.es_s; p.es_h = w.es_h; p.RING = ring[6]; p.CW = L.ffn_post_conv; p.RES = b_F;
        p.ESC = w.exp_scale;
        p.K = w.K; p.M = w.M; p.blk_row = w.blk_row; p.n_used = hp.n_expert_used; p.ntok = 1; p.pos0 = pos;
        p.ring = RING; p.ring_stride = CONV_CH; p.chan_off = 4352; p.astride = blob(w.K);
        const double bytes = 8.0 * (w.es_q + w.es_s + w.es_h);
        for (uint32_t lpr : {4u, 8u, 16u}) for (uint32_t r : {1u, 2u}) {
            const uint32_t rpw = 16 / lpr * r;
            run("moe_down", std::string("moe_down_") + tname(w.type) + "_n1_l" + std::to_string(lpr) + "_r" + std::to_string(r), 128, &p,
                (w.M + rpw - 1) / rpw, 1, bytes);
        }
    }
    {   // fixed cost: trivial dispatch (attention combine over 1 split) and the depth mix
        comb_push c{};
        c.PART = b_part; c.QKV = b_qkv; c.OUT = b_attn; c.OUTQ = b_attnq; c.nsplit = 1;
        auto run_sg = [&](const char * label, const std::string & name, uint32_t wg, uint32_t sg, std::vector<uint32_t> extra,
                          const void * push, uint32_t gx) {
            const int reps = 50;
            cb = vk.begin();
            vk.timestamp(cb, 0);
            const auto & p = pipe(name, wg, sg, extra);
            for (int i = 0; i < reps; ++i) { vk.dispatch(cb, p, push, gx, 1, 1); vk.barrier(cb); }
            vk.timestamp(cb, 1);
            vk.end(cb);
            vk.submit_wait(cb);
            vk.free_cmd(cb);
            cb = VK_NULL_HANDLE;
            printf("%-10s %-30s: %8.1f us\n", label, name.c_str(), vk.read_timestamps(2)[1] / reps * 1e3);
        };
        run_sg("fixed", std::string("attn_combine_") + kv_name(kv), 128, 32, {}, &c, hp.n_head);
        mix_push m{};
        for (int i = 0; i < 5; ++i) m.S[i] = b_A;
        m.Q = L.attn_res_query ? L.attn_res_query : M.output_res_query; m.O = b_xn; m.OQ = b_xnq;
        m.s_stride = hp.n_embd; m.o_stride = hp.n_embd; m.o_qstride = hp.n_embd;
        run_sg("mix", "mix", 576, 16, {5, 1}, &m, 1);
        m.NW[0] = L.ffn_norm;
        run_sg("mix+norm", "mix", 576, 16, {5, 1}, &m, 1);
        {   // alternate 6 different pipelines (as the real graph does) vs repeating one
            const int reps = 20;
            std::vector<const vk_pipeline *> ps;
            for (uint32_t ns = 1; ns <= 6; ++ns) ps.push_back(&pipe("mix", 576, 16, {ns, 1}));
            cb = vk.begin();
            vk.timestamp(cb, 0);
            for (int i = 0; i < reps; ++i)
                for (auto * p : ps) { vk.dispatch(cb, *p, &m, 1, 1, 1); vk.barrier(cb); }
            vk.timestamp(cb, 1);
            vk.end(cb);
            vk.submit_wait(cb);
            vk.free_cmd(cb);
            cb = VK_NULL_HANDLE;
            printf("%-10s %-30s: %8.1f us\n", "switching", "mix ns=1..6 alternating", vk.read_timestamps(2)[1] / (reps * 6) * 1e3);
        }
    }
    {   // raw read bandwidth over 256 MiB of expert weights
        struct { uint64_t SRC, DST; uint32_t n_vec4, iters; } p{L.gate_up.q, b_A, (256u << 20) / 16, 0};
        for (uint32_t iters : {1u, 4u, 16u, 64u}) for (uint32_t wg : {64u, 256u, 1024u}) {
            p.iters = iters;
            const uint32_t threads = p.n_vec4 / iters;
            run("stream", "stream", wg, &p, (threads + wg - 1) / wg, 1, 256.0 * 1048576);
        }
    }
    auto sweep_mv = [&](const char * label, const gpu_mat & w, uint32_t M_rows, uint64_t X, uint32_t xstride, int epi) {
        mv_push p{};
        p.Wq = w.q; p.Ws = w.s; p.Wh = w.h; p.Wg = M.iq1s_grid;
        p.X0 = p.X1 = p.X2 = X; p.Y = out_logits.addr; p.K = w.K; p.M = M_rows; p.b1 = p.b2 = M_rows;
        p.xstride = xstride; p.ystride = M_rows; p.blk_row = w.blk_row; p.ntok = 1; p.cap = hp.softcap;
        const double bytes = (double) (w.es_q + w.es_s + w.es_h) * M_rows / w.M;
        for (uint32_t lpr : {4u, 8u, 16u}) for (uint32_t r : {1u, 2u}) for (uint32_t wg : {64u, 128u, 256u}) {
            const uint32_t rows = wg / lpr * r;
            run(label, mvq_name(w.type, 1, epi, lpr, r), wg, &p, (M_rows + rows - 1) / rows, 1, bytes);
        }
    };
    sweep_mv("lm_head", M.output, hp.n_vocab, b_finq, blob(hp.n_embd), 1);
    sweep_mv("attn_in", L.attn_in[0].w, L.attn_in[0].w.M, b_xnq, blob(hp.n_embd), 0);
}
