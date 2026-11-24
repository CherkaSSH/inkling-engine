// 2DSD FinalizedTreeExecutor: Stage 1 / Stage 2a / Stage 2b speculative decoding for looped Inkling 2.
#pragma once
#include "sampler.h"
#include "twodsd_drafter.h"
#include "twodsd_runner.h"

#include <cstdint>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

struct twodsd_options {
    std::string stage = "stage2b";   // "stage1", "stage2a", "stage2b"
    int k = 8;                       // block width including anchor (1 = depth-only, no drafter)
    int d1 = 1;                      // Stage 1 review depth in [1..R]
    int d2 = 2;                      // Stage 2 review depth in (d1..R)
    float draft_confidence = 0.0f;   // 0 = off; >0 cuts draft block before first slot with conf < threshold
    bool frozen_suffix = true;       // keep d1-rejected suffix as frozen candidate (false only for greedy stage1)
    float stage2_gate_tau = -1.0f;   // <0 = "argmax" gate; [0, 1) = probability decrease threshold
};

struct twodsd_stats {
    int calls = 0;
    int cells = 0;
    int max_live_nodes = 0;
    int generated = 0;               // total output tokens (including initial token after prefill)
    int committed_decode_tokens = 0;
    int accepted_candidates = 0;
    int bonus_tokens = 0;
    int stage1_blocks = 0;
    int stage1_progress_tokens = 0;
    int stage2_reviews = 0;
    int stage2_disagreements = 0;
    int frozen_created = 0;
    int frozen_tokens = 0;
    int promotions = 0;
    int promotion_reused_tokens = 0;
    int promoted_heads_committed = 0;
    int previously_frozen_tokens_committed = 0;
    int forks = 0;
    int pruned_nodes = 0;
    int drafter_batches = 0;
    int drafter_calls = 0;
    int draft_slots = 0;
    int draft_slots_cut = 0;
    int commit_main = 0, commit_frozen = 0, commit_fork = 0, commit_bonus = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double S_count = 0.0;
    double stage1_mean_progress = 0.0;
};

struct twodsd_result {
    std::vector<int32_t> output_ids;
    twodsd_stats stats;
};

// Compute readout depths required by a 2DSD schedule for target loop count R.
std::vector<int> twodsd_readout_depths(const twodsd_options & opts, int R);

class twodsd_executor {
public:
    twodsd_executor(twodsd_runner & runner, twodsd_drafter * drafter, const twodsd_options & opts,
                    const sampler_params & sp, int n_vocab);

    // Run prefill + 2DSD decode for up to max_new tokens, invoking on_token(tok) for each committed token.
    // Stops early if tok is in eos_ids or on_token returns false.
    twodsd_result generate(const std::vector<int32_t> & prompt_ids, int max_new,
                           const std::unordered_set<int32_t> & eos_ids,
                           const std::function<bool(int32_t)> & on_token = {});

private:
    enum role_t { ROLE_MAIN = 0, ROLE_FROZEN = 1, ROLE_FORK = 2 };

    struct node_t {
        int node_id = 0;
        int parent_id = -1;
        int32_t token = 0;
        int position = 0;
        int depth = 0;
        std::map<int32_t, int> children;
        bool registered = false;
        role_t role = ROLE_MAIN;
        std::string origin = "initial";
        bool growing = true;
        bool ever_frozen = false;
        bool promoted = false;
        int proposal_depth = 0;
        std::map<int, int32_t> readouts;
        std::vector<int> frozen_suffix;
        // Sampling only:
        std::map<int, std::vector<float>> dists;
        std::vector<float> proposal_dist;
    };

    struct draft_event {
        int head_id = 0;
        int parent_position = 0;
        int depth = 0;
        std::string cause;
    };

    twodsd_runner & runner;
    twodsd_drafter * drafter = nullptr;
    twodsd_options opts;
    sampler_params sp;
    int n_vocab = 0;
    bool sampling = false;
    std::mt19937_64 rng;

    std::unordered_map<int, node_t> nodes;
    int next_id = 0;
    int cursor_id = -1;
    std::map<int, std::vector<int>> blocks;   // head_id -> [head_id, s1, s2, ...]
    std::vector<draft_event> events;

    int max_new_limit = 0;
    int output_limit = 0;
    std::unordered_set<int32_t> eos;
    std::vector<int32_t> output;
    twodsd_stats stats;

    void reset_candidates();
    int make_child(int parent_id, int32_t token, role_t role, const std::string & origin, int proposal_depth);
    void collect_descendants(int root_id, std::unordered_set<int> & out) const;
    std::vector<int> path_ids(int nid) const;
    void drop_nodes(const std::unordered_set<int> & removed);
    void register_pending();
    void queue_event(int parent_id, int head_id, int depth, const std::string & cause);
    int new_anchor_greedy(int parent_id, int depth, const std::string & cause, role_t role = ROLE_MAIN);
    void freeze_suffix(const std::vector<int> & suffix);
    int scan_greedy(int head_id, const std::vector<int> & suffix, int depth, const std::string & cause);
    void stage1_greedy();
    void stage2_greedy(const std::vector<int> & advanced);
    bool verify_greedy(const std::function<bool(int32_t)> & on_token);

    // Sampling helpers (exact recursive rejection sampling)
    double next_uniform();
    void build_dist(const float * logits, std::vector<float> & dist) const;
    int32_t draw_from(const std::vector<float> & weights);
    int32_t draw_excluding(const std::vector<float> & dist, int32_t excl);
    const std::vector<float> * proposal_of(const node_t & child) const;
    void review_sampled(const std::vector<std::vector<int>> & chains, int depth, const std::string & cause,
                        std::vector<int> & out_passed);
    void stage1_sampled();
    void stage2_sampled(const std::vector<int> & advanced);
    bool verify_sampled(const std::function<bool(int32_t)> & on_token);

    void draft_events();
};
