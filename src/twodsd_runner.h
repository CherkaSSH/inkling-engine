// Multi-pass Inkling 2 tree runner for 2DSD (prelude, mixed-pass core 1..R, per-depth coda readouts,
// tree KV & short-conv planes, feature-tap capture, commit/release).
#pragma once
#include "engine.h"
#include "model.h"
#include "twodsd_drafter.h"
#include "vk.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

struct twodsd_node_reg {
    int node_id = 0;
    int parent_id = -1;   // -1 => parent is last verified prefix token
    int32_t token = 0;
};

class twodsd_runner {
public:
    static constexpr int MAX_NODES = 128;
    static constexpr int MAX_PATH = 64;
    static constexpr int LOGIT_CHUNK = 32;
    static constexpr int PREFILL_FEAT_CHUNK = 512;

    twodsd_runner(model & m, engine & eng, vk_context & vk,
                  const std::vector<int> & readout_depths,
                  const std::vector<int> & feature_layers,
                  bool final_feature,
                  bool verbose);
    ~twodsd_runner();

    void reset();

    // Prefill prompt tokens through prelude, core 1..R, and coda for ALL readout_depths.
    // If drafter != nullptr, captures loop-R feature taps and calls drafter->extend_prefix().
    // Returns pointer to final-token logits (unpadded vocab, valid until next call).
    const float * prefill(const std::vector<int32_t> & toks, twodsd_drafter * drafter = nullptr);

    // Tree node management
    void register_many(const std::vector<twodsd_node_reg> & regs);
    void release(const std::vector<int> & node_ids);

    // Commit verified tree nodes in path order [prefix_length, prefix_length + n) into prefix KV/conv planes.
    // If drafter != nullptr, gathers committed loop-R feature taps and calls drafter->extend_prefix().
    void commit(const std::vector<int> & node_ids, twodsd_drafter * drafter = nullptr);

    // Gather in-flight span features for multiple draft requests into drafter->span_feat_addr().
    // Each entry of `spans` is (depth, path_node_ids); writes contiguous rows and fills span_offs[i].
    void gather_span_features(const std::vector<std::pair<int, std::vector<int>>> & spans,
                              uint64_t dst_addr, std::vector<int> & out_span_offs);

    // Advance active nodes by 1 loop pass (from `loops[i]` to `loops[i] + 1`).
    // - out_readout_rows: indices into `node_ids` whose new depth is in `readout_depths`.
    // - out_argmax: argmax token ID for each readout row.
    // - if need_logits: out_logits filled with [out_readout_rows.size() * hp.n_vocab] f32 logits (with softcap).
    void advance_nodes(const std::vector<int> & node_ids,
                       const std::vector<int> & loops,
                       bool need_logits,
                       std::vector<int> & out_readout_rows,
                       std::vector<int32_t> & out_argmax,
                       std::vector<float> * out_logits = nullptr);

    // Fast path for stage1 d1 == R when all active nodes start at depth 0:
    // executes Prelude + Core(0..R-1) + Coda + LM head in a single command buffer without intermediate node copies.
    void advance_full(const std::vector<int> & node_ids,
                      bool need_logits,
                      std::vector<int32_t> & out_argmax,
                      std::vector<float> * out_logits = nullptr);

    int R = 3;
    int prefix_length = 0;
    int max_len = 0;
    int feat_dim = 0;
    std::vector<int> readout_depths;

    struct {
        double prefill_s = 0, advance_s = 0, commit_s = 0, span_s = 0;
        int advance_calls = 0, advance_cells = 0, peak_live_nodes = 0;
    } timing;

private:
    struct node_info {
        int slot = -1;
        int parent_id = -1;
        int32_t token = 0;
        int pos = 0;
        int depth = 0;
    };

    struct plane_desc_gpu {
        uint64_t pk, pv, pconv;
        uint64_t tk, tv, tconv;
        uint64_t cells, tree_cells;
    };
    static_assert(sizeof(plane_desc_gpu) == 64);

    struct commit_job_gpu {
        uint64_t plane_desc;
        uint32_t slot;
        uint32_t pos;
    };
    static_assert(sizeof(commit_job_gpu) == 16);

    struct later_ctx {
        int n_later = 0;       // 0 = all fresh, n_rows = all later, else mixed
        uint64_t b_idx = 0;    // [n_later] uint32 indices into active batch (for mixed)
        uint64_t b_h12 = 0;    // [n_later][E] f32
        uint64_t b_o17 = 0;    // [n_later][E] f32
    };

    model & M;
    engine & E;
    vk_context & vk;
    const hparams & hp;

    std::vector<int> feature_layers;
    std::vector<int> tap_of_layer;        // size hp.n_layer, -1 if not tapped
    bool final_feature = false;
    int final_tap_idx = -1;

    // Readout depths & plane mapping
    std::vector<int> early_depths;        // readout depths < R
    std::vector<int> depth_to_ro_idx;     // size R + 1, -1 if not a readout depth
    std::vector<int> depth_to_early_idx;  // size R + 1, -1 if not an early depth
    int n_planes = 0;
    int plane_id(int ip, int idx) const;

    // Extra prefix KV/conv buffers for early coda depths (< R)
    std::vector<vk_buffer> extra_kv_bufs;
    vk_buffer extra_conv_buf{};

    // Tree KV & tree conv buffers (all n_planes x MAX_NODES)
    std::vector<vk_buffer> tree_kv_bufs;
    vk_buffer tree_conv_buf{};

    // Plane descriptors table on GPU
    vk_buffer planes_buf{};

    // Node state + feature taps + scratch buffers
    vk_buffer state_buf{};
    uint64_t b_node_b0 = 0, b_node_pre = 0, b_node_h12 = 0, b_node_o17 = 0;
    uint64_t b_node_feat = 0;             // [(n_ro + 1) * MAX_NODES][feat_dim] f32 (extra bank = sink)
    uint64_t b_prefill_feat = 0;          // [PREFILL_FEAT_CHUNK][feat_dim] f32 (if feat_dim > 0)
    uint64_t b_commit_feat = 0;           // [MAX_NODES][feat_dim] f32 (if feat_dim > 0)
    uint64_t b_work_b0 = 0, b_work_pre = 0, b_work_h12 = 0, b_work_o17 = 0;
    uint64_t b_later_h12 = 0, b_later_o17 = 0;
    uint64_t b_sub_cur = 0, b_sub_invc = 0, b_sub_ctl = 0;
    uint64_t b_row_meta = 0;              // [n_slots][MAX_NODES][80] uint32
    uint64_t b_idx_buf = 0;               // reusable uint32 index arrays for gather/scatter
    uint64_t b_commit_jobs = 0;           // [n_planes * MAX_NODES] commit_job_gpu

    uint32_t * h_row_meta = nullptr;
    uint32_t * h_idx_buf = nullptr;
    commit_job_gpu * h_commit_jobs = nullptr;
    size_t idx_cursor = 0;

    // Logits staging chunk (native GPU) + lazy host-readback staging + host-readback argmax
    vk_buffer logits_buf{};
    vk_buffer logits_host_buf{};
    vk_buffer argmax_buf{};
    uint32_t * h_argmax = nullptr;
    std::vector<float> prefill_last_logits;

    // Live node registry & slot free list
    std::unordered_map<int, node_info> nodes;
    std::vector<int> free_slots;

    void push_dispatch(const vk_pipeline & p, const void * push, size_t bytes,
                       uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool barrier = true);
    void push_dispatch_indirect(const vk_pipeline & p, const void * push, size_t bytes,
                                VkDeviceSize ind_off, bool barrier = true, bool pre_barrier = true);
    uint64_t upload_u32_vec(const std::vector<uint32_t> & v);
    void gather_f32(uint64_t src, uint64_t dst, uint64_t idx, uint32_t dim, uint32_t n,
                    uint32_t src_stride, uint32_t src_off, uint32_t dst_stride, uint32_t dst_off);
    void scatter_f32(uint64_t src, uint64_t dst, uint64_t idx, uint32_t dim, uint32_t n,
                     uint32_t src_stride, uint32_t src_off, uint32_t dst_stride, uint32_t dst_off);
    void build_row_meta(int meta_slot, int row_idx, const node_info & ni, int plane);
    void run_lm_head(int n_ro, bool need_logits, std::vector<float> * out_logits);
    uint64_t tree_layer(int ip, int n_rows, uint64_t meta_addr, uint32_t max_pos,
                        uint64_t in, uint64_t out, std::vector<uint64_t> & blocks,
                        const later_ctx & later);
};
