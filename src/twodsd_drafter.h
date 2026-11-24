// 2DSD loop-context DFlash / DSpark drafter (native safetensors + mask_embedding.pt loader, GPU execution).
#pragma once
#include "engine.h"
#include "model.h"
#include "vk.h"

#include <cstdint>
#include <string>
#include <vector>

struct twodsd_draft_req {
    int32_t head = 0;       // anchor token ID
    int k = 8;              // block width including anchor (drafts k - 1 tokens)
    int span_off = 0;       // row offset into drafter->span_feat_addr()
    int span_len = 0;       // number of in-flight span rows at [prefix_len, prefix_len + span_len)
};

struct twodsd_draft_out {
    std::vector<int32_t> tokens;      // k - 1 drafted token IDs
    std::vector<float> confidence;    // k - 1 acceptance probabilities (1.0 if no confidence head)
};

class twodsd_drafter {
public:
    static constexpr int MAX_BATCH_LEAVES = 8;
    static constexpr int MAX_BLOCK = 8;
    static constexpr int MAX_TOTAL_Q = MAX_BATCH_LEAVES * MAX_BLOCK;
    static constexpr int MAX_TOTAL_SLOTS = MAX_BATCH_LEAVES * (MAX_BLOCK - 1);
    static constexpr int MAX_TOTAL_SPAN = 256;
    static constexpr int MAX_CTX_CHUNK = 256;
    static constexpr int NSPLIT_MAX = 64;

    twodsd_drafter(const std::string & dir, model & target, engine & eng, vk_context & vk, int n_ctx, bool verbose,
                   int draft_vocab = 0, bool draft_q4 = false);
    ~twodsd_drafter();

    void reset() { cached_prefix = 0; }
    void truncate(int n) { if (n < cached_prefix) cached_prefix = n; }

    // Project n verified loop-R feature rows [n][feat_dim] (GPU address) into prefix KV cache at [pos0, pos0 + n).
    void extend_prefix(uint64_t feat_addr, uint32_t feat_stride_floats, int pos0, int n);

    // GPU address of contiguous span-feature staging buffer [MAX_TOTAL_SPAN][feat_dim] f32.
    // Caller (twodsd_runner) gathers all leaves' in-flight span features here before calling draft_many().
    uint64_t span_feat_addr() const { return b_span_feat; }
    int max_span_rows() const { return MAX_TOTAL_SPAN; }

    // Draft multiple leaves in one (or chunked <= MAX_BATCH_LEAVES) GPU batch.
    // All leaves share verified prefix [0, prefix_len); each leaf reads its span rows from span_feat_addr()
    // at [req.span_off, req.span_off + req.span_len).
    void draft_many(int prefix_len, const std::vector<twodsd_draft_req> & reqs, std::vector<twodsd_draft_out> & outs,
                    float conf_thresh = 0.0f);

    // Metadata from config.json
    std::vector<int> feature_layers;   // physical target layers whose pre-layer inputs are tapped
    bool final_feature = false;        // whether final-norm output is appended to features
    int target_loops = 3;
    int block_size = 8;
    int feat_dim = 0;                  // (feature_layers.size() + final_feature) * n_embd
    bool has_dspark = false;
    bool has_confidence = false;
    int first_slot = 1;                // 1 = anchor at 0, draft slots 1..k-1; 0 = sample_from_anchor
    int cached_prefix = 0;

    struct {
        double extend_s = 0, draft_s = 0;
        int extend_calls = 0, extend_rows = 0, draft_batches = 0, draft_leaves = 0;
    } timing;

private:
    struct layer_t {
        gpu_mat qkv, kv, wo, gate_up, down;
        uint64_t input_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0;
    };

    model & M;
    engine & E;
    vk_context & vk;
    int n_ctx = 0;
    int n_layer = 5;
    int n_embd = 2304;
    int n_ff = 9216;
    int n_head = 24;
    int n_head_kv = 8;
    int head_dim = 128;
    int n_vocab = 0;
    int draft_n_vocab = 0;
    int markov_rank = 256;
    float rope_theta = 1e6f;
    float eps = 1e-6f;

    gpu_mat fc;
    gpu_mat draft_output;
    uint64_t b_hidden_norm = 0, b_norm = 0;
    uint64_t b_w1 = 0, b_w2_q = 0, b_w2_s = 0, b_conf_w = 0, b_hot_ids = 0;
    float conf_b = 0.0f;
    std::vector<layer_t> layers;
    std::vector<float> mask_embd;

    vk_buffer weights_buf{};
    size_t w_used = 0;
    struct alloc_t { uint64_t addr; uint8_t * host; };
    alloc_t w_alloc(size_t bytes);

    // Persistent verified prefix KV cache: one buffer per layer ([n_ctx][8][128] f16 for K, then V)
    std::vector<vk_buffer> kv_bufs;
    std::vector<uint64_t> k_cache, v_cache;

    // In-flight span KV cache (reused per draft_many call): [n_layer] x [MAX_TOTAL_SPAN][8][128] f16 K+V
    vk_buffer span_kv_buf{};
    std::vector<uint64_t> sk_cache, sv_cache;

    // Scratch activation buffer + host-readback output buffer
    vk_buffer act_buf{}, out_buf{};
    uint64_t b_span_feat = 0;
    uint64_t b_fcq = 0, b_fc16 = 0, b_ctx_raw = 0, b_ctx_norm = 0, b_ctx_normq = 0, b_ctx16 = 0, b_kv_tmp = 0;
    uint64_t b_x = 0, b_tmp = 0, b_x_norm = 0, b_xq = 0, b_x16 = 0, b_qkv = 0;
    uint64_t b_part = 0, b_attnq = 0, b_gu = 0, b_actq = 0;
    uint64_t b_hid_f32 = 0, b_hidq = 0, b_hid16 = 0, b_base_logits = 0;
    uint64_t b_qpos = 0, b_span_pos = 0, b_leaves = 0, b_slot_src = 0;
    uint64_t b_prev = 0, b_leaf_info = 0, b_wg_max_v = 0, b_wg_max_i = 0, b_ind = 0;
    size_t o_ind = 0;
    float * h_x = nullptr;
    uint32_t * h_qpos = nullptr;
    uint32_t * h_span_pos = nullptr;
    uint32_t * h_leaves = nullptr;
    uint32_t * h_slot_src = nullptr;
    uint32_t * h_prev = nullptr;
    uint32_t * h_leaf_info = nullptr;

    uint64_t b_out_toks = 0, b_out_conf = 0;
    uint32_t * h_out_toks = nullptr;
    float * h_out_conf = nullptr;

    void dispatch(VkCommandBuffer cb, const vk_pipeline & p, const void * push, size_t push_bytes,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool barrier = true);
    void dispatch_indirect(VkCommandBuffer cb, const vk_pipeline & p, const void * push, size_t push_bytes,
                           size_t ind_off, bool barrier = true);
    void mvq_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X, uint32_t xstride, uint64_t Y,
                 uint32_t ystride, uint32_t M_rows, int n, bool barrier = true, size_t ind_off = SIZE_MAX);
    void xmx_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X16, uint32_t xstride, uint32_t r_end,
                 uint64_t Y, uint32_t ystride, int n, bool barrier = true, size_t ind_off = SIZE_MAX);
    void to_f16_run(VkCommandBuffer cb, uint64_t X, uint32_t n_elems, uint64_t Y, bool barrier = true);
    void project_context_cb(VkCommandBuffer cb, uint64_t feat_addr, uint32_t feat_stride_floats, int n,
                            uint64_t pos_addr, uint32_t pos0, uint32_t dst0, bool to_prefix);
    void draft_batch_chunk(int prefix_len, const twodsd_draft_req * reqs, int n_leaves, twodsd_draft_out * outs,
                           float conf_thresh);
};
