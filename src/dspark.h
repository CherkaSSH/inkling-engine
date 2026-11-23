// DSpark speculative drafter for Inkling-2-Mini (DFlare 4-tap mixing + 3-layer bidirectional block transformer +
// recurrent RNNHead Markov sampler with folded output projection).
#pragma once
#include "engine.h"
#include "gguf.h"
#include "model.h"
#include "vk.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct dspark_draw {
    uint32_t k = 0;
    uint32_t pad = 0;
    uint32_t ids[64]{};
    float probs[64]{};
};

class dspark {
public:
    static constexpr int BLOCK = 8;
    static constexpr int MAX_DRAFT = 7;
    static constexpr int FRNN_RING = 16;
    static constexpr int NSPLIT_MAX = 64;

    dspark(const std::string & path, model & target, engine & eng, vk_context & vk, int n_ctx, bool verbose);
    ~dspark();

    // Inject n target token taps (from eng.taps_addr()) at context positions [pos0, pos0 + n).
    void inject(uint64_t taps_addr, uint32_t tap_stride, int pos0, int n);

    // Draft n_draft (1..7) tokens starting from anchor at position pos0.
    // temp <= 0: greedy; temp > 0: probabilistic top-64 softmax sampling using uniforms[0..n_draft-1].
    void draft(int32_t anchor, int pos0, int n_draft, float temp, const float * uniforms,
               std::vector<int32_t> & out_toks, std::vector<dspark_draw> * out_draws = nullptr);

    void reset() {}
    void save_state(int slot);
    void load_state(int slot);
    size_t state_bytes() const;

    int block_size = BLOCK;
    int n_vocab = 0;
    struct { double inject_s = 0, draft_s = 0; int inject_calls = 0, draft_calls = 0; } timing;

private:
    struct layer_t {
        gpu_mat kv_ctx, qkv, wo, gate_up, down;
        uint64_t attn_norm = 0, ffn_norm = 0, dflare_norm = 0;
        uint64_t q_norm = 0, k_norm = 0, k_ctx_norm = 0;
        bool is_swa = false;
    };

    model & M;
    engine & E;
    vk_context & vk;
    int n_ctx;
    int n_layer = 3;
    int n_embd = 2304;
    int n_ff = 9216;
    int n_head = 24;
    int n_head_kv = 8;
    int head_dim = 128;
    int swa_window = 1024;
    int swa_cells = 1536;
    int markov_rank = 256;
    float rope_theta = 1e6f;
    float softcap = 30.0f;

    std::vector<layer_t> layers;
    std::vector<float> mask_embd;

    // GPU weight buffer (single allocation)
    vk_buffer weights_buf{};
    size_t w_used = 0;
    struct alloc_t { uint64_t addr; uint8_t * host; };
    alloc_t w_alloc(size_t bytes);
    uint64_t upload_f32(const gguf_tensor & t);
    gpu_mat upload_mat(const std::vector<const gguf_tensor *> & parts);

    uint64_t b_alpha = 0;       // [4][4] f32 softmaxed dspark_fuse
    uint64_t b_dspark_norm = 0; // [2304] f32
    uint64_t b_output_norm = 0; // [2304] f32
    uint64_t b_w1 = 0;          // [n_vocab_padded][256] bf16
    uint64_t b_wrnn = 0;        // [768][5120] f16
    uint64_t b_brnn = 0;        // [768] f32
    uint64_t b_wfold_q = 0;     // [n_vocab][8][32] int8
    uint64_t b_wfold_s = 0;     // [n_vocab][8] f16
    uint64_t b_bfold = 0;       // [n_vocab] f32

    // Persistent KV cache & f_rnn ring
    std::vector<vk_buffer> kv_bufs;
    std::vector<uint64_t> k_cache, v_cache;
    std::vector<uint32_t> cells;
    vk_buffer frnn_buf{};
    std::vector<vk_buffer> saved;
    void copy_state(int slot, bool save);

    // Scratch activations + host-cached outputs
    vk_buffer act_buf{}, out_buf{};
    uint64_t b_mix16 = 0, b_mixq = 0, b_kv_tmp = 0;
    uint64_t b_x = 0, b_tmp = 0, b_xq = 0, b_qkv = 0, b_part = 0, b_attnq = 0, b_gu = 0, b_actq = 0;
    uint64_t b_hid_f32 = 0, b_hid_q = 0, b_base_logits = 0, b_static = 0, b_rnn_state = 0;
    uint64_t b_prev = 0, b_latent_q8 = 0, b_logits = 0;
    uint64_t b_wg_max_v = 0, b_wg_max_i = 0, b_cand_v = 0, b_cand_i = 0, b_cand_cnt = 0;
    float * h_x = nullptr;
    uint32_t * h_prev = nullptr;
    uint64_t b_out_toks = 0, b_out_draws = 0;
    uint32_t * h_out_toks = nullptr;
    dspark_draw * h_out_draws = nullptr;

    void dispatch(VkCommandBuffer cb, const vk_pipeline & p, const void * push, size_t push_bytes,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool barrier = true);
    void mvq_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X, uint32_t xstride, uint64_t Y,
                 uint32_t ystride, uint32_t M_rows, int n, bool barrier = true);
    void xmx_run(VkCommandBuffer cb, const gpu_mat & w, uint64_t X16, uint32_t xstride, uint32_t r_end,
                 uint64_t Y, uint32_t ystride, int n, bool barrier = true);
    void fold_output_proj(const gguf_tensor & w_ho, const gguf_tensor & b_ho);
};
