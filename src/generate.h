// Shared autoregressive + DSpark speculative decoding loop (used by CLI and HTTP server).
#pragma once
#include "dspark.h"
#include "engine.h"
#include "sampler.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

struct decode_result {
    int generated = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    int spec_steps = 0;
    bool hit_length = false;
    const float * last_logits = nullptr;
};

// Generates up to max_tokens starting from prompt logits lg (length n_vocab).
//   on_token(tok, logits) -> return false to stop early (stop sequence, client disconnect, etc.);
//                            logits points to the target model's n_vocab logits for tok.
//   on_commit(pos0, toks, n_commit, n_invalidated) -> optional hook invoked whenever tokens are committed to KV;
//                            cells [pos0 + n_commit, pos0 + n_commit + n_invalidated) were speculatively overwritten.
inline decode_result decode_tokens(
    engine & E, dspark * D, int draft_n, sampler & sm, int n_vocab,
    int32_t eos, int32_t end_sampling, int max_tokens, const float * lg,
    const std::function<bool(int32_t, const float *)> & on_token,
    const std::function<void(int, const int32_t *, int, int)> & on_commit = nullptr) {
    decode_result r;
    r.last_logits = lg;
    if (max_tokens <= 0) {
        r.hit_length = true;
        return r;
    }

    if (!D) {
        while (true) {
            const int32_t next = sm.sample(lg, n_vocab);
            if (next == eos || next == end_sampling) break;
            ++r.generated;
            if (!on_token(next, lg)) break;
            if (r.generated >= max_tokens) { r.hit_length = true; break; }
            if (E.pos >= E.n_ctx) { r.hit_length = true; break; }
            const int p0 = E.pos;
            lg = E.forward(&next, 1, false);
            if (on_commit) on_commit(p0, &next, 1, 0);
        }
        r.last_logits = lg;
        return r;
    }

    int32_t anchor = sm.sample(lg, n_vocab);
    if (anchor == eos || anchor == end_sampling) return r;
    ++r.generated;
    if (!on_token(anchor, lg)) return r;
    if (r.generated >= max_tokens) { r.hit_length = true; return r; }
    if (E.pos >= E.n_ctx) { r.hit_length = true; return r; }

    std::vector<int32_t> dt, vt;
    std::vector<dspark_draw> draws;
    float uniforms[dspark::MAX_DRAFT];

    while (true) {
        const int room_ctx = E.n_ctx - E.pos - 1;
        const int room_gen = max_tokens - r.generated;
        const int K = std::min({draft_n, room_ctx, room_gen - 1});
        const int p0 = E.pos;
        if (K <= 0) {
            lg = E.forward(&anchor, 1, false);
            D->inject(E.taps_addr(), E.tap_stride(), p0, 1);
            if (on_commit) on_commit(p0, &anchor, 1, 0);
            anchor = sm.sample(lg, n_vocab);
            if (anchor == eos || anchor == end_sampling) break;
            ++r.generated;
            if (!on_token(anchor, lg)) break;
            if (r.generated >= max_tokens) { r.hit_length = true; break; }
            if (E.pos >= E.n_ctx) { r.hit_length = true; break; }
            continue;
        }

        if (sm.temp() > 0.0f) {
            for (int s = 0; s < K; ++s) uniforms[s] = sm.next_uniform();
        }
        D->draft(anchor, p0, K, sm.temp(), uniforms, dt, sm.temp() > 0.0f ? &draws : nullptr);
        vt.resize(K + 1);
        vt[0] = anchor;
        for (int s = 0; s < K; ++s) vt[s + 1] = dt[s];

        const float * all_lg = E.forward(vt.data(), K + 1, true);
        int32_t bonus = -1;
        const int n_acc = sm.verify_draft(all_lg, n_vocab, K, dt.data(),
                                          sm.temp() > 0.0f ? draws.data() : nullptr, bonus);
        r.draft_proposed += K;
        r.draft_accepted += n_acc;
        ++r.spec_steps;

        int stop_at = -1;
        for (int s = 0; s < n_acc; ++s) {
            if (dt[s] == eos || dt[s] == end_sampling) { stop_at = s; break; }
            ++r.generated;
            if (!on_token(dt[s], all_lg + (size_t) s * n_vocab)) { stop_at = s; break; }
            if (r.generated >= max_tokens) { r.hit_length = true; stop_at = s; break; }
        }

        const int n_commit = (stop_at >= 0) ? (stop_at + 1) : (n_acc + 1);
        E.pos = p0 + n_commit;
        if (on_commit) on_commit(p0, vt.data(), n_commit, K + 1 - n_commit);
        D->inject(E.taps_addr(), E.tap_stride(), p0, n_commit);
        lg = all_lg + (size_t) (n_commit - 1) * n_vocab;

        if (stop_at >= 0) break;
        if (bonus == eos || bonus == end_sampling) break;
        ++r.generated;
        if (!on_token(bonus, all_lg + (size_t) n_acc * n_vocab)) break;
        if (r.generated >= max_tokens) { r.hit_length = true; break; }
        if (E.pos >= E.n_ctx) { r.hit_length = true; break; }
        anchor = bonus;
    }

    r.last_logits = lg;
    return r;
}
