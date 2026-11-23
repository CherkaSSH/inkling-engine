#pragma once
#include <cstdint>
#include <random>
#include <vector>

struct sampler_params {
    float temp = 1.0f;     // 0 = greedy
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    uint64_t seed = 0;
};

struct dspark_draw;

class sampler {
public:
    explicit sampler(const sampler_params & p);
    int32_t sample(const float * logits, int n_vocab);
    float next_uniform();
    float temp() const { return p.temp; }
    // Verify n_draft speculative tokens against target_logits[(n_draft + 1) * n_vocab].
    // Returns n_acc in [0..n_draft] and writes the corrected/bonus token to bonus_tok.
    int verify_draft(const float * target_logits, int n_vocab, int n_draft,
                     const int32_t * draft_toks, const dspark_draw * draws, int32_t & bonus_tok);
private:
    void build_dist(const float * logits, int n);
    int32_t draw_cand();
    sampler_params p;
    std::mt19937_64 rng;
    std::vector<std::pair<float, int32_t>> cand;
};
