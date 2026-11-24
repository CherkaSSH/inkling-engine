// Forward pass of Inkling 2 Mini on the GPU: one command buffer per call, recorded on the fly.
#pragma once
#include "model.h"
#include "vk.h"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

// KV-cache storage: f16, or TurboQuant (rotated Lloyd-Max codes, shaders/turboquant.glsl) at 4 / 3 bits
enum class kv_type { f16, tq4, tq3 };
inline const char * kv_name(kv_type k) { return k == kv_type::f16 ? "f16" : k == kv_type::tq4 ? "tq4" : "tq3"; }

class engine {
public:
    // tokens per forward call (prefill chunk). 1024 fills the MoE kernels' 64-entry expert tiles (~64 entries per
    // expert); measured +14% prefill over 512, while 2048 adds only ~3% for twice the activations and SWA KV.
    static constexpr int MAX_T = 1024;
    static constexpr int NT = 8;             // token tile of the batched kernels; the decode MoE path takes <= NT tokens
    static constexpr int RING = 16;          // conv history ring (positions)
    static constexpr int NSPLIT_MAX = 64;

    engine(model & m, vk_context & vk, int n_ctx, kv_type kv, bool verbose);
    ~engine();

    // Runs tokens at positions [pos, pos+n). Logits of the last token (all n if all_logits), unpadded vocab.
    const float * forward(const int32_t * toks, int n, bool all_logits);
    // process a long prompt in chunks of ubatch (<= MAX_T) tokens; returns the last token's logits
    const float * prefill(const std::vector<int32_t> & toks, const std::function<void(int, int)> & on_chunk = {});
    void kbench();   // development aid: isolated kernel timings
    void reset() { pos = 0; }
    // Enable capturing DSpark target feature taps (visits 5, 23, 41, and final norm 48) in forward().
    void enable_taps();
    uint64_t taps_addr() const { return taps_buf.addr; }
    uint32_t tap_stride() const { return (uint32_t) (MAX_T * hp.n_embd); }
    const vk_pipeline & pipe(const std::string & name, uint32_t wg, uint32_t subgroup, std::vector<uint32_t> extra = {});
    // Prompt-cache checkpoints: copies of the state that a later position can overwrite for an earlier one, i.e.
    // the conv rings and the sliding-window KV slots. Full-attention cells are indexed by position, so a saved
    // state at position p stays usable as long as cells [0, p) still hold the same tokens (the caller tracks that).
    void save_state(int slot);
    void load_state(int slot);
    size_t state_bytes() const;

    int pos = 0;
    int n_ctx;
    kv_type kv;
    int ubatch = MAX_T;
    int stream_tail_skip = 0;        // --stream-tail-skip K (0..7, opt-in): skip missed experts at ranks 8-K..7 on decode
    float stream_standin = 0.0f;     // --stream-standin BUDGET (opt-in): substitute resident expert if weight*gap <= BUDGET
    bool profile = false;
    std::vector<std::pair<std::string, double>> prof;   // per-dispatch-kind GPU time (ms), when profile
    struct { double embed = 0, record = 0, gpu = 0, gpu_exec = 0, gpu_sync = 0, stream = 0; int calls = 0, syncs = 0; } timing;   // host-side seconds per phase

private:
    friend class twodsd_runner;
    model & M;
    vk_context & vk;
    const hparams & hp;
    std::unordered_map<std::string, vk_pipeline> pipes;

    // buffers
    vk_buffer act, conv, out_logits, taps_buf{}, ids_host{}, slot_tbl{};
    std::vector<vk_buffer> saved;   // prompt-cache checkpoints
    void copy_state(int slot, bool save);
    std::vector<vk_buffer> kv_bufs;   // one K+V buffer per cache slot
    uint64_t b_emb, b_A, b_B, b_F, b_h6, b_h12[2], b_out17[2];
    uint64_t b_mix, b_msg, b_ctl, b_g, b_moe_in, b_moe_ctl, b_xn, b_moe_xn, b_inv_mix, b_inv_msg, b_inv_ffn;
    uint64_t b_qkv, b_q, b_r, b_attn, b_part, b_logit, b_ids, b_wts, b_counter, b_fin;
    uint64_t b_xnq, b_moeq, b_attnq, b_actq, b_finq;   // int8 activation blobs (shaders/common.glsl)
    uint64_t b_x16, b_act16;                            // f16 activations for the XMX matmuls
    uint64_t b_cnt, b_off, b_list, b_tiles, b_ind, b_mo; // batched MoE: routing groups, tile worklist, indirect args, per-entry outputs
    VkDeviceSize o_ind = 0;
    uint8_t * h_emb;
    std::vector<uint64_t> k_cache, v_cache, ring;   // per slot
    std::vector<uint32_t> cells;                     // per slot
    std::vector<bool> slot_swa;
    int swa_cells;

    // look-ahead expert prefetching (decode ntok=1)
    int prefetch_k = 6;
    int prefetch_max = 2;
    bool prefetch_res = true;
    bool prefetch_mix = false;

    // recording state
    VkCommandBuffer cb = VK_NULL_HANDLE;
    int ntok = 0;
    double t_rec0 = 0;
    std::vector<std::string> ts_names;
    void begin_cb();
    void flush_cb();
    void dispatch(const vk_pipeline & p, const void * push, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool barrier = true);
    void dispatch_indirect(const vk_pipeline & p, const void * push, VkDeviceSize ind_off, bool barrier = true, bool pre_barrier = true);

    void mix(const std::vector<uint64_t> & states, uint64_t query, int nq, uint64_t out, const uint64_t * nw,
             uint64_t inv = 0, uint64_t outq = 0, bool barrier = true);
    void norm(const uint64_t * src, uint32_t s_stride, const uint64_t * nw, int n, uint64_t out, uint64_t outq);
    // epilogue operands of mvq: EPI 2 = short conv (ring, conv_w, channel offset) + residual unless blockstart
    struct mvq_epi {
        uint64_t ring = 0, conv_w = 0, res = 0;
        uint32_t chan_off = 0, blockstart = 0, rows = 0;   // rows: override M (0 = all rows)
    };
    void xmx_dense(const gpu_mat & w, uint64_t X, uint32_t xstride, uint32_t r_begin, uint32_t r_end, uint64_t Y,
                   uint32_t ystride, uint32_t yoff, bool barrier);
    void to_f16(uint64_t X, uint32_t n, uint64_t Y);
    void conv_res(uint64_t mo, uint32_t n_used, uint64_t wts, uint64_t res, uint64_t ring_slot, uint64_t conv_w,
                  uint32_t chan_off, uint64_t Y);
    void mvq(const gpu_mat & w, const uint64_t X[3], uint32_t xstride, uint32_t b1, uint32_t b2, uint64_t Y, uint32_t ystride,
             uint32_t yoff, int epi, const mvq_epi & e, int n, bool barrier = true);
    uint64_t layer(int slot, int ip, uint64_t in, uint64_t out, std::vector<uint64_t> & blocks,
                   const std::vector<uint64_t> * bank, uint64_t bank_out, int next_ip = -1);
    void output(uint64_t cur, const std::vector<uint64_t> & blocks, bool all_logits);
};
