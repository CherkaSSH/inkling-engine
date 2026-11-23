// Inkling 2 (inkling2_loop) weights repacked into GPU-friendly layouts.
#pragma once
#include "gguf.h"
#include "vk.h"

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

struct hparams {
    int n_layer = 0;         // physical layers
    int n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0;
    int n_vocab = 0, n_vocab_padded = 0;
    int n_swa = 0, n_rel = 0, n_rel_extent = 0, n_conv = 0, block_size = 0;
    float eps = 1e-6f, qk_clip = 0, rel_clip = 0, log_alpha = 0, log_floor = 0;
    float situ_beta = 0, situ_lb = 0, expert_scale = 1, softcap = 0;
    std::vector<bool> is_swa;
    int loop_start = 0, loop_end = 0, n_passes = 1, gate_rank = 0;
    int n_slots() const { return n_layer + (n_passes - 1) * (loop_end - loop_start); }
};

// A weight matrix on the GPU, in the engine's repacked layout (see shaders/quant.glsl)
struct gpu_mat {
    uint32_t type = 0;
    uint64_t q = 0, s = 0, h = 0;      // plane device addresses
    uint32_t K = 0, M = 0;             // input dim, rows (per expert)
    uint32_t blk_row = 0;              // blocks per row (BF16/F16: K/16)
    uint64_t es_q = 0, es_s = 0, es_h = 0;
    uint64_t exp_scale = 0;            // optional per-expert f32 scale[n_expert] (NVFP4)
    bool streamed = false;             // true when experts are served from the MoE LRU cache
    bool raw_layout = false;           // true when streamed experts stay in native GGUF layout (e.g. Q8_0_RAW)
};

struct model_options {
    bool requant_attn = false;
    int64_t mem_limit_bytes = -1;      // -1 = auto (Vulkan heap), >0 = total memory cap in bytes (--mem)
    int64_t moe_cache_mib = -1;        // -1 = auto, 0 = resident only (--no-stream), >0 = explicit MoE budget (--stream N)
    bool stream_all = false;           // true when --stream without size forces all MoE layers to stream
    bool direct_io = true;             // load/reload streamed experts from SSD with O_DIRECT (zero page-cache growth)
    // Engine/KV/DSpark sizing so --mem reserves exact memory for KV cache + runtime before sizing MoE cache:
    int n_ctx = 16384;
    int kv_code_bytes = 256;           // f16: 256, tq4: 68, tq3: 52
    int cache_slots = 0;               // server prompt-cache checkpoints
    bool with_dspark = false;
};

// rows of several projections sharing an input-dim and a type, concatenated
struct mat_group {
    gpu_mat w;
    uint32_t yoff = 0;   // output offset in the canonical QKV layout
    uint32_t b1 = 0, b2 = 0;
};

struct layer_weights {
    std::vector<mat_group> attn_in;
    gpu_mat wo, router, gate_up, down;
    uint64_t attn_norm = 0, q_norm = 0, k_norm = 0, v_norm = 0, ffn_norm = 0;
    uint64_t q_clip = 0, rel_clip = 0, rel_bias = 0;
    uint64_t k_conv = 0, v_conv = 0, attn_post_conv = 0, ffn_post_conv = 0;
    uint64_t attn_res_query = 0, ffn_res_query = 0;
    int attn_res_nq = 0;
    uint64_t probs_b = 0;
    std::vector<float> probs_b_cpu;     // host copy of exp_probs_b.bias (size n_expert)
    uint64_t msg_query = 0, ctrl = 0;   // loop layers only
};

class model {
public:
    model(const std::string & path, vk_context & vk, bool verbose, const model_options & opts = {});
    ~model();

    std::unique_ptr<gguf_file> file;
    hparams hp;
    std::vector<layer_weights> layers;
    gpu_mat output;
    uint64_t output_norm = 0, output_res_query = 0;
    uint64_t iq1s_grid = 0;
    const gguf_tensor * tok_embd = nullptr;   // stays in the mmap (CPU lookup)
    std::vector<float> tok_norm;
    size_t gpu_bytes = 0;

    // CPU: dequantized + RMS-normalized embedding of token id into out[n_embd]
    void embed(int32_t id, float * out) const;

    // MoE expert streaming cache & idle unload
    bool has_streamed() const { return !moe_pools.empty(); }
    bool experts_unloaded() const { return !experts_loaded; }
    bool is_expert_cached(int il, uint32_t e) const {
        return il >= 0 && il < (int) streamed_layers.size() && streamed_layers[il].pool_idx >= 0 &&
               e < streamed_layers[il].slot_of.size() && streamed_layers[il].slot_of[e] >= 0;
    }
    bool is_expert_ready(int il, uint32_t e) const {
        if (il < 0 || il >= (int) streamed_layers.size()) return false;
        const auto & sl = streamed_layers[il];
        if (sl.pool_idx < 0 || e >= sl.slot_of.size()) return false;
        const int32_t s = sl.slot_of[e];
        return s >= 0 && moe_pools[sl.pool_idx].slot_pending[s].load(std::memory_order_acquire) == 0;
    }
    void unload_experts(bool verbose = true);
    void reload_experts(bool verbose = true);
    void ensure_experts(int il, const uint32_t * unique_ids, int n_unique, const uint16_t * counts, int n_tok,
                        uint64_t * out_gu, uint64_t * out_dn);
    void prefetch_experts(int il, const uint32_t * pred_ids, int n_pred, int max_prefetch);
    void poll_prefetch();
    bool has_active_prefetch() const;
    void drain_prefetch();
    void on_gpu_idle() { gpu_pinned_tick = 0; }
    struct moe_cache_stats_t {
        uint64_t hits = 0, misses = 0, bytes_streamed = 0, bytes_io = 0;
        uint64_t prefetch_issued = 0, prefetch_hits = 0;
        uint64_t skipped = 0, standins = 0;
        double stream_s = 0.0, io_s = 0.0, repack_s = 0.0;
    } moe_stats;

    struct uring_reader;

private:
    struct chunk { vk_buffer buf; size_t used = 0; };
    struct moe_slot {
        uint64_t addr_gu = 0, addr_dn = 0;
        uint8_t * host_gu = nullptr, * host_dn = nullptr;
        int layer = -1, expert = -1;
        uint64_t last_use = 0;
        bool prefetched = false;
    };
    struct moe_pool {
        size_t gu_bytes = 0, dn_bytes = 0, slot_bytes = 0;
        size_t n_slots = 0;
        std::vector<vk_buffer> bufs;
        std::vector<moe_slot> slots;
        std::unique_ptr<std::atomic<int>[]> slot_pending;
    };
    struct streamed_layer {
        int pool_idx = -1;
        float visit_weight = 1.0f;
        const gguf_tensor * src_gu = nullptr;
        const gguf_tensor * src_dn = nullptr;
        std::vector<int32_t> slot_of;   // expert -> slot index in moe_pools[pool_idx], -1 if not cached
        std::vector<float> freq;        // exponentially decayed activation frequency (LRFU)
    };

    vk_context & vk;
    std::vector<chunk> chunks;          // dense weights (stay resident)
    std::vector<chunk> moe_chunks;      // pinned resident MoE weights (can be unloaded on idle)
    std::vector<moe_pool> moe_pools;
    std::vector<streamed_layer> streamed_layers;
    std::vector<bool> pinned_layers;
    std::vector<const gguf_tensor *> moe_src_gu, moe_src_dn;
    bool experts_loaded = true;
    float cache_lambda = 0.95f;         // LRFU decay per token (0 = plain LRU)
    uint64_t lru_tick = 0;
    uint64_t gpu_pinned_tick = 0;       // slots with last_use >= gpu_pinned_tick are currently read by GPU
    int direct_fd = -1;                 // O_DIRECT fd for zero-page-cache SSD expert streaming (-1 = pread+FADV_DONTNEED)
    bool use_direct_io = false;
    std::unique_ptr<uring_reader> reader;

    struct alloc_t { uint64_t addr; uint8_t * host; };
    alloc_t gpu_alloc_from(std::vector<chunk> & pool, size_t bytes, const char * label, size_t min_chunk);
    alloc_t gpu_alloc(size_t bytes);
    alloc_t moe_alloc(size_t bytes);
    uint64_t upload_f32(const gguf_tensor & t);
    gpu_mat upload_mat(const std::vector<const gguf_tensor *> & parts, bool force_f16 = false, bool force_q4k = false,
                       bool to_moe_pool = false);
    void alloc_moe_pools();
    void drop_page_cache(bool keep_tok_embd = true) const;
};
