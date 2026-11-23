#include "sampler.h"
#include "dspark.h"

#include <algorithm>
#include <cmath>

sampler::sampler(const sampler_params & p_) : p(p_), rng(p_.seed ? p_.seed : std::random_device{}()) {}

float sampler::next_uniform() {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    return u(rng);
}

void sampler::build_dist(const float * logits, int n) {
    // top-k by partial sort (k bounded), then temperature softmax, min-p, top-p, renormalized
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
    const double inv = tot > 0.0 ? 1.0 / tot : 0.0;
    for (auto & c : cand) c.first = (float) (c.first * inv);
}

int32_t sampler::draw_cand() {
    double tot = 0;
    for (auto & c : cand) tot += c.first;
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (auto & c : cand) { r -= c.first; if (r <= 0) return c.second; }
    return cand.back().second;
}

int32_t sampler::sample(const float * logits, int n) {
    if (p.temp <= 0.0f) return (int32_t) (std::max_element(logits, logits + n) - logits);
    build_dist(logits, n);
    return draw_cand();
}

int sampler::verify_draft(const float * target_logits, int n_vocab, int n_draft,
                          const int32_t * draft_toks, const dspark_draw * draws, int32_t & bonus_tok) {
    if (p.temp <= 0.0f) {
        for (int s = 0; s < n_draft; ++s) {
            const float * row = target_logits + (size_t) s * n_vocab;
            const int32_t t = (int32_t) (std::max_element(row, row + n_vocab) - row);
            if (t != draft_toks[s]) {
                bonus_tok = t;
                return s;
            }
        }
        const float * row = target_logits + (size_t) n_draft * n_vocab;
        bonus_tok = (int32_t) (std::max_element(row, row + n_vocab) - row);
        return n_draft;
    }

    auto q_prob = [](const dspark_draw & d, int32_t tok) -> float {
        const uint32_t k = std::min<uint32_t>(d.k, 64u);
        for (uint32_t i = 0; i < k; ++i) {
            if ((int32_t) d.ids[i] == tok) return d.probs[i];
        }
        return 0.0f;
    };

    for (int s = 0; s < n_draft; ++s) {
        build_dist(target_logits + (size_t) s * n_vocab, n_vocab);
        const int32_t x = draft_toks[s];
        float px = 0.0f;
        for (const auto & c : cand) {
            if (c.second == x) { px = c.first; break; }
        }
        const float qx = draws ? q_prob(draws[s], x) : 0.0f;
        if (px > 0.0f && qx > 0.0f) {
            const double alpha = std::min(1.0, (double) px / (double) qx);
            if ((double) next_uniform() < alpha) continue;
        }
        // Rejected: sample from normalized residual max(0, P(v) - Q(v))
        double sum_r = 0.0;
        std::vector<double> res(cand.size());
        for (size_t j = 0; j < cand.size(); ++j) {
            const double qv = draws ? (double) q_prob(draws[s], cand[j].second) : 0.0;
            res[j] = std::max(0.0, (double) cand[j].first - qv);
            sum_r += res[j];
        }
        if (sum_r > 1e-12) {
            std::uniform_real_distribution<double> u(0.0, sum_r);
            double r = u(rng);
            bonus_tok = cand.back().second;
            for (size_t j = 0; j < cand.size(); ++j) {
                r -= res[j];
                if (r <= 0.0) { bonus_tok = cand[j].second; break; }
            }
        } else {
            bonus_tok = draw_cand();
        }
        return s;
    }

    bonus_tok = sample(target_logits + (size_t) n_draft * n_vocab, n_vocab);
    return n_draft;
}
