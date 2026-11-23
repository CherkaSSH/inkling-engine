#include "sampler.h"

#include <algorithm>
#include <cmath>

sampler::sampler(const sampler_params & p_) : p(p_), rng(p_.seed ? p_.seed : std::random_device{}()) {}

int32_t sampler::sample(const float * logits, int n) {
    if (p.temp <= 0.0f) return (int32_t) (std::max_element(logits, logits + n) - logits);
    // top-k by partial sort (k bounded), then temperature softmax, min-p, top-p
    const int k = p.top_k > 0 ? std::min(p.top_k, n) : n;
    cand.resize(n);
    for (int i = 0; i < n; ++i) cand[i] = {logits[i], i};
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [](auto & a, auto & b) { return a.first > b.first; });
    cand.resize(k);
    const float mx = cand[0].first;
    double sum = 0;
    for (auto & c : cand) { c.first = expf((c.first - mx) / p.temp); sum += c.first; }
    for (auto & c : cand) c.first = (float) (c.first / sum);
    size_t keep = cand.size();
    const float floor = p.min_p * cand[0].first;
    for (size_t i = 1; i < cand.size(); ++i) if (cand[i].first < floor) { keep = i; break; }
    double cum = 0;
    for (size_t i = 0; i < keep; ++i) { cum += cand[i].first; if (cum >= p.top_p) { keep = i + 1; break; } }
    cand.resize(keep);
    double tot = 0;
    for (auto & c : cand) tot += c.first;
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (auto & c : cand) { r -= c.first; if (r <= 0) return c.second; }
    return cand.back().second;
}
