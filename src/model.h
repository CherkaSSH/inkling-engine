// Inkling 2 (inkling2_loop) weights repacked into GPU-friendly layouts.
#pragma once
#include "gguf.h"
#include "vk.h"

#include <array>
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
    uint32_t blk_row = 0;              // blocks per row (F16: K/16)
    uint64_t es_q = 0, es_s = 0, es_h = 0;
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
    uint64_t msg_query = 0, ctrl = 0;   // loop layers only
};

class model {
public:
    model(const std::string & path, vk_context & vk, bool verbose, bool requant_attn = false);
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

private:
    struct chunk { vk_buffer buf; size_t used = 0; };
    vk_context & vk;
    std::vector<chunk> chunks;
    struct alloc_t { uint64_t addr; uint8_t * host; };
    alloc_t gpu_alloc(size_t bytes);
    uint64_t upload_f32(const gguf_tensor & t);
    gpu_mat upload_mat(const std::vector<const gguf_tensor *> & parts, bool force_f16 = false, bool force_q4k = false);
};
