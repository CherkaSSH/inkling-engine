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

class sampler {
public:
    explicit sampler(const sampler_params & p);
    int32_t sample(const float * logits, int n_vocab);
private:
    sampler_params p;
    std::mt19937_64 rng;
    std::vector<std::pair<float, int32_t>> cand;
};
