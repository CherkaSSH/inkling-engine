#include "twodsd.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <numeric>

std::vector<int> twodsd_readout_depths(const twodsd_options & opts, int R) {
    if (opts.stage != "stage1" && opts.stage != "stage2a" && opts.stage != "stage2b")
        die("2dsd: unknown stage '%s' (expected stage1, stage2a, or stage2b)", opts.stage.c_str());
    if (opts.k < 1 || opts.k > 16) die("2dsd: k=%d must be in [1, 16]", opts.k);
    if (opts.d1 < 1 || opts.d1 > R) die("2dsd: d1=%d must be in [1, %d]", opts.d1, R);
    if (opts.stage != "stage1" && !(opts.d1 < opts.d2 && opts.d2 < R))
        die("2dsd: stage '%s' requires d1 < d2 < R (%d < %d < %d)", opts.stage.c_str(), opts.d1, opts.d2, R);
    std::vector<int> depths = {opts.d1, R};
    if (opts.stage != "stage1") depths.push_back(opts.d2);
    std::sort(depths.begin(), depths.end());
    depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
    return depths;
}

twodsd_executor::twodsd_executor(twodsd_runner & runner_, twodsd_drafter * drafter_, const twodsd_options & opts_,
                                 const sampler_params & sp_, int n_vocab_)
    : runner(runner_), drafter(drafter_), opts(opts_), sp(sp_), n_vocab(n_vocab_),
      sampling(sp_.temp > 0.0f), rng(sp_.seed ? sp_.seed : std::random_device{}()) {
    const auto req_depths = twodsd_readout_depths(opts, runner.R);
    if (req_depths != runner.readout_depths)
        die("2dsd: runner readout depths do not match schedule");
    if (opts.k > 1 && !drafter)
        die("2dsd: k=%d > 1 requires a drafter", opts.k);
    if (drafter && opts.k > drafter->block_size)
        die("2dsd: k=%d exceeds drafter block_size=%d", opts.k, drafter->block_size);
    if (!opts.frozen_suffix && (opts.stage != "stage1" || sampling))
        die("2dsd: --2dsd-no-frozen is only valid for greedy stage1");
    if (opts.draft_confidence < 0.0f || opts.draft_confidence > 1.0f)
        die("2dsd: draft_confidence=%.3f must be in [0, 1]", opts.draft_confidence);
    if (opts.draft_confidence > 0.0f && drafter && !drafter->has_confidence)
        die("2dsd: draft_confidence requires a drafter with a confidence head");
}

void twodsd_executor::reset_candidates() {
    nodes.clear();
    next_id = 0;
    cursor_id = -1;
    blocks.clear();
    events.clear();
}

int twodsd_executor::make_child(int parent_id, int32_t token, role_t role, const std::string & origin, int proposal_depth) {
    if (parent_id >= 0) {
        auto & parent = nodes.at(parent_id);
        auto it = parent.children.find(token);
        if (it != parent.children.end()) return it->second;
    }
    node_t n;
    n.node_id = next_id++;
    n.parent_id = parent_id;
    n.token = token;
    n.position = (parent_id < 0) ? runner.prefix_length : (nodes.at(parent_id).position + 1);
    n.role = role;
    n.origin = origin;
    n.proposal_depth = proposal_depth;
    const int id = n.node_id;
    nodes.emplace(id, std::move(n));
    if (parent_id >= 0) nodes.at(parent_id).children[token] = id;
    return id;
}

void twodsd_executor::collect_descendants(int root_id, std::unordered_set<int> & out) const {
    std::vector<int> st = {root_id};
    while (!st.empty()) {
        int cur = st.back();
        st.pop_back();
        if (!out.insert(cur).second) continue;
        auto it = nodes.find(cur);
        if (it == nodes.end()) continue;
        for (const auto & [tok, cid] : it->second.children) st.push_back(cid);
    }
}

std::vector<int> twodsd_executor::path_ids(int nid) const {
    std::vector<int> res;
    int cur = nid;
    while (cur >= 0) {
        res.push_back(cur);
        auto it = nodes.find(cur);
        if (it == nodes.end()) break;
        cur = it->second.parent_id;
    }
    std::reverse(res.begin(), res.end());
    return res;
}

void twodsd_executor::drop_nodes(const std::unordered_set<int> & removed) {
    if (removed.empty()) return;
    std::vector<int> reg;
    reg.reserve(removed.size());
    for (int id : removed) {
        auto it = nodes.find(id);
        if (it != nodes.end() && it->second.registered) reg.push_back(id);
    }
    if (!reg.empty()) runner.release(reg);
    for (int id : removed) {
        auto it = nodes.find(id);
        if (it == nodes.end()) continue;
        if (it->second.parent_id >= 0) {
            auto pit = nodes.find(it->second.parent_id);
            if (pit != nodes.end()) pit->second.children.erase(it->second.token);
        }
    }
    for (int id : removed) nodes.erase(id);
    stats.pruned_nodes += (int) removed.size();
}

void twodsd_executor::register_pending() {
    std::vector<node_t *> pending;
    for (auto & [id, n] : nodes) {
        if (!n.registered) pending.push_back(&n);
    }
    std::sort(pending.begin(), pending.end(), [](const node_t * a, const node_t * b) {
        return a->position != b->position ? a->position < b->position : a->node_id < b->node_id;
    });
    if (!pending.empty()) {
        std::vector<twodsd_node_reg> regs;
        regs.reserve(pending.size());
        for (node_t * n : pending) {
            regs.push_back({n->node_id, n->parent_id, n->token});
            n->registered = true;
        }
        runner.register_many(regs);
    }
    stats.max_live_nodes = std::max(stats.max_live_nodes, (int) nodes.size());
}

void twodsd_executor::queue_event(int parent_id, int head_id, int depth, const std::string & cause) {
    const auto & head = nodes.at(head_id);
    if (head.position >= output_limit) return;
    events.push_back({head_id, nodes.at(parent_id).position, depth, cause});
}

int twodsd_executor::new_anchor_greedy(int parent_id, int depth, const std::string & cause, role_t role) {
    const auto & parent = nodes.at(parent_id);
    const int32_t token = parent.readouts.at(depth);
    if (parent.children.count(token)) die("2dsd: new anchor duplicates existing proposal");
    const int head_id = make_child(parent_id, token, role, cause, depth);
    queue_event(parent_id, head_id, depth, cause);
    return head_id;
}

void twodsd_executor::freeze_suffix(const std::vector<int> & suffix) {
    if (suffix.empty()) return;
    auto & head = nodes.at(suffix[0]);
    head.role = ROLE_FROZEN;
    head.frozen_suffix = suffix;
    for (int id : suffix) {
        auto & n = nodes.at(id);
        n.growing = false;
        n.ever_frozen = true;
    }
    stats.frozen_created++;
    stats.frozen_tokens += (int) suffix.size();
}

int twodsd_executor::scan_greedy(int head_id, const std::vector<int> & suffix, int depth, const std::string & cause) {
    int parent_id = head_id;
    int passed = 0;
    nodes.at(head_id).growing = true;
    for (size_t idx = 0; idx < suffix.size(); ++idx) {
        const int cid = suffix[idx];
        auto & child = nodes.at(cid);
        if (child.parent_id != parent_id || child.depth < depth)
            die("2dsd: block suffix lost ancestry or review readout");
        if (nodes.at(parent_id).readouts.at(depth) != child.token) {
            if (opts.frozen_suffix) {
                freeze_suffix(std::vector<int>(suffix.begin() + idx, suffix.end()));
            } else {
                std::unordered_set<int> rem;
                collect_descendants(cid, rem);
                drop_nodes(rem);
            }
            new_anchor_greedy(parent_id, depth, cause + "_reject");
            return passed;
        }
        child.growing = true;
        child.proposal_depth = depth;
        child.origin = cause + "_accepted";
        parent_id = cid;
        passed++;
    }
    if (nodes.at(parent_id).position + 1 < output_limit) {
        new_anchor_greedy(parent_id, depth, cause + "_frontier");
    }
    return passed;
}

void twodsd_executor::stage1_greedy() {
    if (opts.d1 == runner.R) return;
    std::vector<int> keys;
    keys.reserve(blocks.size());
    for (const auto & [k, v] : blocks) keys.push_back(k);

    for (int head_id : keys) {
        auto it = nodes.find(head_id);
        if (it == nodes.end()) {
            blocks.erase(head_id);
            continue;
        }
        if (it->second.depth < opts.d1) continue;
        std::vector<int> ids = std::move(blocks.at(head_id));
        blocks.erase(head_id);
        if (!it->second.growing) continue;
        if (it->second.depth != opts.d1) die("2dsd: growing block missed d1 review");
        std::vector<int> suffix(ids.begin() + 1, ids.end());
        const int passed = scan_greedy(head_id, suffix, opts.d1, "d1");
        stats.stage1_blocks++;
        stats.stage1_progress_tokens += 1 + passed;
    }
}

void twodsd_executor::stage2_greedy(const std::vector<int> & advanced) {
    if (opts.stage == "stage1") return;
    std::unordered_set<int> handled;
    for (int pid : advanced) {
        auto pit = nodes.find(pid);
        if (pit == nodes.end()) continue;
        const auto & parent = pit->second;
        if (parent.depth != opts.d2 || !parent.growing || handled.count(pid)) continue;
        int main_id = -1, frozen_id = -1;
        for (const auto & [tok, cid] : parent.children) {
            const auto & c = nodes.at(cid);
            if (c.role == ROLE_MAIN) main_id = cid;
            else if (c.role == ROLE_FROZEN) frozen_id = cid;
        }
        if (main_id < 0) continue;
        stats.stage2_reviews++;
        const int32_t predicted = parent.readouts.at(opts.d2);
        if (predicted == nodes.at(main_id).token) continue;
        stats.stage2_disagreements++;
        if (frozen_id >= 0 && predicted == nodes.at(frozen_id).token) {
            auto & frozen = nodes.at(frozen_id);
            std::vector<int> ids = frozen.frozen_suffix;
            if (ids.empty() || ids[0] != frozen_id) die("2dsd: promotion has no frozen block suffix");
            for (int id : ids) {
                if (nodes.at(id).depth != opts.d2) die("2dsd: promotion suffix not at d2");
                handled.insert(id);
            }
            frozen.promoted = true;
            frozen.frozen_suffix.clear();
            stats.promotions++;
            std::vector<int> suffix(ids.begin() + 1, ids.end());
            const int passed = scan_greedy(frozen_id, suffix, opts.d2, "promotion");
            stats.promotion_reused_tokens += 1 + passed;
        } else if (opts.stage == "stage2b" && parent.position + 1 < output_limit) {
            if (parent.children.count(predicted)) die("2dsd: d2 fork duplicates existing proposal");
            new_anchor_greedy(pid, opts.d2, "d2_fork", ROLE_FORK);
            stats.forks++;
        }
    }
}

bool twodsd_executor::verify_greedy(const std::function<bool(int32_t)> & on_token) {
    std::vector<int> accepted;
    std::unordered_set<int> removed;
    bool stopped = false;

    while (nodes.at(cursor_id).depth == runner.R) {
        const int cur_id = cursor_id;
        auto & current = nodes.at(cur_id);
        const int32_t token = current.readouts.at(runner.R);
        auto cit = current.children.find(token);
        int chosen_id = -1;
        int source = 0; // 0=main, 1=frozen, 2=fork, 3=bonus
        if (cit == current.children.end()) {
            chosen_id = make_child(cur_id, token, ROLE_MAIN, "bonus", runner.R);
            source = 3;
            stats.bonus_tokens++;
        } else {
            chosen_id = cit->second;
            const auto & chosen = nodes.at(chosen_id);
            source = (int) chosen.role;
            if (source == ROLE_MAIN && chosen.ever_frozen && chosen.proposal_depth == 0) source = ROLE_FROZEN;
            stats.accepted_candidates++;
            if (chosen.promoted) stats.promoted_heads_committed++;
            if (chosen.ever_frozen) stats.previously_frozen_tokens_committed++;
        }
        for (const auto & [tok, sid] : current.children) {
            if (sid != chosen_id) collect_descendants(sid, removed);
        }
        accepted.push_back(cur_id);
        cursor_id = chosen_id;
        const int32_t chosen_tok = nodes.at(chosen_id).token;
        output.push_back(chosen_tok);
        stats.committed_decode_tokens++;
        if (source == 0) stats.commit_main++;
        else if (source == 1) stats.commit_frozen++;
        else if (source == 2) stats.commit_fork++;
        else stats.commit_bonus++;

        bool cont = true;
        if (on_token) cont = on_token(chosen_tok);
        if (!cont || eos.count(chosen_tok) || (int) output.size() >= max_new_limit) {
            stopped = true;
            break;
        }
        if (source == 3) {
            queue_event(cur_id, chosen_id, runner.R, "bonus");
        }
    }

    if (!accepted.empty()) {
        drop_nodes(removed);
        runner.commit(accepted, drafter);
        nodes.at(cursor_id).parent_id = -1;
        for (int id : accepted) nodes.erase(id);
        for (auto it = blocks.begin(); it != blocks.end(); ) {
            if (!nodes.count(it->first)) it = blocks.erase(it);
            else ++it;
        }
    }
    return stopped;
}

// ---- Sampling (exact recursive rejection sampling) ---------------------------------------------

double twodsd_executor::next_uniform() {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    return u(rng);
}

void twodsd_executor::build_dist(const float * logits, std::vector<float> & dist) const {
    const int k = sp.top_k > 0 ? std::min(sp.top_k, n_vocab) : n_vocab;
    std::vector<std::pair<float, int32_t>> cand(n_vocab);
    for (int i = 0; i < n_vocab; ++i) cand[i] = {logits[i], i};
    if (k < n_vocab) {
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        cand.resize(k);
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto & a, const auto & b) { return a.first > b.first; });
    }
    const float mx = cand[0].first;
    double sum = 0.0;
    for (auto & c : cand) { c.first = expf((c.first - mx) / sp.temp); sum += c.first; }
    for (auto & c : cand) c.first = (float) (c.first / sum);

    size_t keep = cand.size();
    if (sp.min_p > 0.0f) {
        const float floor = sp.min_p * cand[0].first;
        for (size_t i = 1; i < cand.size(); ++i) if (cand[i].first < floor) { keep = i; break; }
    }
    if (sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < keep; ++i) { cum += cand[i].first; if (cum >= sp.top_p) { keep = i + 1; break; } }
    }
    cand.resize(keep);
    double tot = 0.0;
    for (const auto & c : cand) tot += c.first;
    const double inv = tot > 0.0 ? 1.0 / tot : 0.0;

    dist.assign(n_vocab, 0.0f);
    for (const auto & c : cand) dist[c.second] = (float) (c.first * inv);
}

int32_t twodsd_executor::draw_from(const std::vector<float> & weights) {
    double tot = 0.0;
    for (float w : weights) tot += (double) w;
    if (tot <= 0.0) return 0;
    double r = next_uniform() * tot;
    int32_t last_nz = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (weights[i] > 0.0f) {
            last_nz = i;
            r -= (double) weights[i];
            if (r <= 0.0) return i;
        }
    }
    return last_nz;
}

int32_t twodsd_executor::draw_excluding(const std::vector<float> & dist, int32_t excl) {
    double tot = 0.0;
    for (int i = 0; i < n_vocab; ++i) if (i != excl) tot += (double) dist[i];
    if (tot <= 0.0) return -1;
    double r = next_uniform() * tot;
    int32_t last_nz = -1;
    for (int i = 0; i < n_vocab; ++i) {
        if (i != excl && dist[i] > 0.0f) {
            last_nz = i;
            r -= (double) dist[i];
            if (r <= 0.0) return i;
        }
    }
    return last_nz;
}

const std::vector<float> * twodsd_executor::proposal_of(const node_t & child) const {
    if (!child.proposal_dist.empty()) return &child.proposal_dist;
    if (child.proposal_depth == 0) return nullptr;
    return &nodes.at(child.parent_id).dists.at(child.proposal_depth);
}

void twodsd_executor::review_sampled(const std::vector<std::vector<int>> & chains, int depth, const std::string & cause,
                                     std::vector<int> & out_passed) {
    out_passed.clear();
    out_passed.reserve(chains.size());
    for (const auto & chain : chains) {
        const int head_id = chain[0];
        nodes.at(head_id).growing = true;
        int parent_id = head_id;
        int passed = 0;
        bool rejected = false;
        for (size_t idx = 1; idx < chain.size(); ++idx) {
            const int cid = chain[idx];
            auto & child = nodes.at(cid);
            if (child.parent_id != parent_id || child.depth < depth)
                die("2dsd: block suffix lost ancestry or review readout");
            const float prob = nodes.at(parent_id).dists.at(depth)[child.token];
            if (prob < 1.0f - 1e-7f && next_uniform() >= (double) prob) {
                freeze_suffix(std::vector<int>(chain.begin() + idx, chain.end()));
                int32_t tok = draw_excluding(nodes.at(parent_id).dists.at(depth), child.token);
                if (tok >= 0 && !nodes.at(parent_id).children.count(tok)) {
                    const int new_head = make_child(parent_id, tok, ROLE_MAIN, cause + "_reject", depth);
                    queue_event(parent_id, new_head, depth, cause + "_reject");
                }
                rejected = true;
                break;
            }
            child.growing = true;
            child.proposal_depth = depth;
            child.origin = cause + "_accepted";
            parent_id = cid;
            passed++;
        }
        if (!rejected && nodes.at(parent_id).position + 1 < output_limit) {
            const int32_t tok = draw_from(nodes.at(parent_id).dists.at(depth));
            if (!nodes.at(parent_id).children.count(tok)) {
                const int new_head = make_child(parent_id, tok, ROLE_MAIN, cause + "_frontier", depth);
                queue_event(parent_id, new_head, depth, cause + "_frontier");
            }
        }
        out_passed.push_back(passed);
    }
}

void twodsd_executor::stage1_sampled() {
    if (opts.d1 == runner.R) return;
    std::vector<int> keys;
    for (const auto & [k, v] : blocks) keys.push_back(k);

    std::vector<std::vector<int>> chains;
    for (int head_id : keys) {
        auto it = nodes.find(head_id);
        if (it == nodes.end()) {
            blocks.erase(head_id);
            continue;
        }
        if (it->second.depth < opts.d1) continue;
        std::vector<int> ids = std::move(blocks.at(head_id));
        blocks.erase(head_id);
        if (!it->second.growing) continue;
        if (it->second.depth != opts.d1) die("2dsd: growing block missed d1 review");
        chains.push_back(std::move(ids));
    }
    if (chains.empty()) return;
    std::vector<int> passed_counts;
    review_sampled(chains, opts.d1, "d1", passed_counts);
    for (int p : passed_counts) {
        stats.stage1_blocks++;
        stats.stage1_progress_tokens += 1 + p;
    }
}

void twodsd_executor::stage2_sampled(const std::vector<int> & advanced) {
    if (opts.stage == "stage1") return;
    std::vector<std::tuple<int, int, int>> evs;
    for (int pid : advanced) {
        auto pit = nodes.find(pid);
        if (pit == nodes.end()) continue;
        const auto & parent = pit->second;
        if (parent.depth != opts.d2 || !parent.growing) continue;
        int main_id = -1, frozen_id = -1;
        for (const auto & [tok, cid] : parent.children) {
            const auto & c = nodes.at(cid);
            if (c.role == ROLE_MAIN) main_id = cid;
            else if (c.role == ROLE_FROZEN) frozen_id = cid;
        }
        if (main_id >= 0) evs.emplace_back(pid, main_id, frozen_id);
    }
    if (evs.empty()) return;
    stats.stage2_reviews += (int) evs.size();

    std::vector<int> promo_frozen;
    std::vector<std::tuple<int, int, int>> forks;
    for (const auto & [pid, main_id, frozen_id] : evs) {
        const auto & parent = nodes.at(pid);
        const int32_t m_tok = nodes.at(main_id).token;
        const int32_t f_tok = frozen_id >= 0 ? nodes.at(frozen_id).token : -1;
        bool promote = false, do_fork = false;
        if (opts.stage2_gate_tau < 0.0f) {
            const int32_t mode = parent.readouts.at(opts.d2);
            promote = (frozen_id >= 0 && mode == f_tok);
            do_fork = (!promote && mode != m_tok);
        } else {
            const float deep = parent.dists.at(opts.d2)[m_tok];
            const float shallow = parent.dists.at(opts.d1)[m_tok];
            const float tau = opts.stage2_gate_tau;
            const bool gate = (tau == 0.0f) ? (deep < shallow) : (deep <= (1.0f - tau) * shallow);
            const float f_deep = frozen_id >= 0 ? parent.dists.at(opts.d2)[f_tok] : -1.0f;
            promote = (frozen_id >= 0 && f_deep > deep && (tau == 0.0f || gate));
            do_fork = (!promote && gate);
        }
        if (promote) {
            promo_frozen.push_back(frozen_id);
        } else if (do_fork) {
            stats.stage2_disagreements++;
            if (opts.stage == "stage2b" && parent.position + 1 < output_limit) {
                forks.emplace_back(pid, main_id, frozen_id);
            }
        }
    }
    stats.stage2_disagreements += (int) promo_frozen.size();

    if (!promo_frozen.empty()) {
        std::vector<std::vector<int>> chains;
        for (int fid : promo_frozen) {
            auto & frozen = nodes.at(fid);
            std::vector<int> ids = frozen.frozen_suffix;
            if (ids.empty() || ids[0] != fid) die("2dsd: promotion has no frozen suffix");
            for (int id : ids) if (nodes.at(id).depth != opts.d2) die("2dsd: promotion suffix not at d2");
            frozen.promoted = true;
            frozen.frozen_suffix.clear();
            stats.promotions++;
            chains.push_back(std::move(ids));
        }
        std::vector<int> passed_counts;
        review_sampled(chains, opts.d2, "promotion", passed_counts);
        for (int p : passed_counts) stats.promotion_reused_tokens += 1 + p;
    }

    for (const auto & [pid, main_id, frozen_id] : forks) {
        const auto & p_d2 = nodes.at(pid).dists.at(opts.d2);
        const auto & p_d1 = nodes.at(pid).dists.at(opts.d1);
        std::vector<float> residual(n_vocab, 0.0f);
        double tot = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            const float r = std::max(0.0f, p_d2[i] - p_d1[i]);
            residual[i] = r;
            tot += (double) r;
        }
        const int32_t m_tok = nodes.at(main_id).token;
        tot -= residual[m_tok];
        residual[m_tok] = 0.0f;
        if (frozen_id >= 0) {
            const int32_t f_tok = nodes.at(frozen_id).token;
            tot -= residual[f_tok];
            residual[f_tok] = 0.0f;
        }
        if (tot <= 1e-12) continue;
        const float inv = (float) (1.0 / tot);
        for (float & v : residual) v *= inv;
        const int32_t tok = draw_from(residual);
        if (nodes.at(pid).children.count(tok)) continue;
        const int head_id = make_child(pid, tok, ROLE_FORK, "d2_fork", opts.d2);
        nodes.at(head_id).proposal_dist = std::move(residual);
        queue_event(pid, head_id, opts.d2, "d2_fork");
        stats.forks++;
    }
}

bool twodsd_executor::verify_sampled(const std::function<bool(int32_t)> & on_token) {
    std::vector<int> accepted;
    std::unordered_set<int> removed;
    bool stopped = false;

    while (nodes.at(cursor_id).depth == runner.R) {
        const int cur_id = cursor_id;
        auto & current = nodes.at(cur_id);
        std::vector<float> target = current.dists.at(runner.R);

        std::vector<int> cands;
        cands.reserve(current.children.size());
        for (const auto & [tok, cid] : current.children) cands.push_back(cid);
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            return (int) nodes.at(a).role < (int) nodes.at(b).role;
        });

        int chosen_id = -1;
        for (int cid : cands) {
            const auto & child = nodes.at(cid);
            const std::vector<float> * prop = proposal_of(child);
            double ratio = 0.0;
            if (!prop) {
                ratio = (double) target[child.token];
            } else {
                const double t = (double) target[child.token];
                const double g = (double) (*prop)[child.token];
                if (g <= 0.0) die("2dsd: candidate has zero mass in its proposal");
                ratio = t / g;
            }
            if (next_uniform() < ratio) {
                chosen_id = cid;
                break;
            }
            double sum = 0.0;
            if (!prop) {
                target[child.token] = 0.0f;
                for (float v : target) sum += (double) v;
            } else {
                for (int i = 0; i < n_vocab; ++i) {
                    target[i] = std::max(0.0f, target[i] - (*prop)[i]);
                    sum += (double) target[i];
                }
            }
            if (sum > 1e-12) {
                const float inv = (float) (1.0 / sum);
                for (float & v : target) v *= inv;
            } else {
                target = current.dists.at(runner.R);
            }
        }

        int source = 0;
        if (chosen_id < 0) {
            const int32_t tok = draw_from(target);
            chosen_id = make_child(cur_id, tok, ROLE_MAIN, "bonus", runner.R);
            source = 3;
            stats.bonus_tokens++;
        } else {
            const auto & chosen = nodes.at(chosen_id);
            source = (int) chosen.role;
            if (source == ROLE_MAIN && chosen.ever_frozen && chosen.proposal_depth == 0) source = ROLE_FROZEN;
            stats.accepted_candidates++;
            if (chosen.promoted) stats.promoted_heads_committed++;
            if (chosen.ever_frozen) stats.previously_frozen_tokens_committed++;
        }

        for (const auto & [tok, sid] : current.children) {
            if (sid != chosen_id) collect_descendants(sid, removed);
        }
        accepted.push_back(cur_id);
        cursor_id = chosen_id;
        const int32_t chosen_tok = nodes.at(chosen_id).token;
        output.push_back(chosen_tok);
        stats.committed_decode_tokens++;
        if (source == 0) stats.commit_main++;
        else if (source == 1) stats.commit_frozen++;
        else if (source == 2) stats.commit_fork++;
        else stats.commit_bonus++;

        bool cont = true;
        if (on_token) cont = on_token(chosen_tok);
        if (!cont || eos.count(chosen_tok) || (int) output.size() >= max_new_limit) {
            stopped = true;
            break;
        }
        if (source == 3) {
            queue_event(cur_id, chosen_id, runner.R, "bonus");
        }
    }

    if (!accepted.empty()) {
        drop_nodes(removed);
        runner.commit(accepted, drafter);
        nodes.at(cursor_id).parent_id = -1;
        for (int id : accepted) nodes.erase(id);
        for (auto it = blocks.begin(); it != blocks.end(); ) {
            if (!nodes.count(it->first)) it = blocks.erase(it);
            else ++it;
        }
    }
    return stopped;
}

void twodsd_executor::draft_events() {
    std::vector<draft_event> evs;
    evs.swap(events);

    std::unordered_set<int> seen;
    std::vector<int> plan_heads;
    std::vector<twodsd_draft_req> reqs;
    std::vector<std::pair<int, std::vector<int>>> spans;

    int remaining_cap = std::max(0, twodsd_runner::MAX_NODES - (int) nodes.size() - 2);

    for (const auto & ev : evs) {
        auto it = nodes.find(ev.head_id);
        if (it == nodes.end() || !it->second.growing) continue;
        if (!seen.insert(ev.head_id).second || !it->second.children.empty())
            die("2dsd: anchor scheduled to draft twice");
        const auto & head = it->second;
        int width = std::min(opts.k, output_limit - head.position);
        blocks[ev.head_id] = {ev.head_id};
        if (width <= 1 || !drafter) continue;
        width = std::min(width, remaining_cap + 1);
        if (width <= 1) continue;
        remaining_cap -= (width - 1);

        std::vector<int> path = path_ids(ev.head_id);
        if (runner.prefix_length + (int) path.size() != head.position + 1 || ev.parent_position + 1 != head.position)
            die("2dsd: draft anchor and conditioning parent positions differ");
        path.pop_back(); // span is [cursor .. parent]

        twodsd_draft_req req;
        req.head = head.token;
        req.k = width;
        req.span_len = (ev.depth == runner.R) ? 0 : (int) path.size();
        reqs.push_back(req);
        spans.emplace_back(ev.depth, ev.depth == runner.R ? std::vector<int>{} : std::move(path));
        plan_heads.push_back(ev.head_id);
    }

    if (!reqs.empty()) {
        std::vector<int> span_offs;
        runner.gather_span_features(spans, drafter->span_feat_addr(), span_offs);
        for (size_t i = 0; i < reqs.size(); ++i) reqs[i].span_off = span_offs[i];

        std::vector<twodsd_draft_out> outs;
        drafter->draft_many(runner.prefix_length, reqs, outs, opts.draft_confidence);

        for (size_t i = 0; i < reqs.size(); ++i) {
            const int head_id = plan_heads[i];
            const auto & toks = outs[i].tokens;
            const auto & conf = outs[i].confidence;
            size_t keep = toks.size();
            if (opts.draft_confidence > 0.0f) {
                for (size_t s = 0; s < conf.size(); ++s) {
                    if (conf[s] < opts.draft_confidence) { keep = s; break; }
                }
                stats.draft_slots_cut += (int) (toks.size() - keep);
            }
            int parent_id = head_id;
            for (size_t s = 0; s < keep; ++s) {
                parent_id = make_child(parent_id, toks[s], ROLE_MAIN, "raw_draft", 0);
                blocks[head_id].push_back(parent_id);
            }
            stats.draft_slots += (int) keep;
        }
        stats.drafter_batches++;
        stats.drafter_calls += (int) reqs.size();
    }

    register_pending();
}

twodsd_result twodsd_executor::generate(const std::vector<int32_t> & prompt_ids, int max_new,
                                        const std::unordered_set<int32_t> & eos_ids,
                                        const std::function<bool(int32_t)> & on_token) {
    if (prompt_ids.empty() || max_new < 1 || (int) prompt_ids.size() + max_new > runner.max_len)
        die("2dsd: invalid prompt (%zu) or max_new (%d) for ctx=%d", prompt_ids.size(), max_new, runner.max_len);

    reset_candidates();
    runner.reset();
    if (drafter) drafter->reset();
    max_new_limit = max_new;
    output_limit = (int) prompt_ids.size() + max_new;
    eos = eos_ids;
    output.clear();
    output.reserve(max_new);
    stats = {};

    const double t0 = now_s();
    const float * last_logits = runner.prefill(prompt_ids, drafter);
    int32_t first = 0;
    if (sampling) {
        std::vector<float> dist;
        build_dist(last_logits, dist);
        first = draw_from(dist);
    } else {
        first = (int32_t) (std::max_element(last_logits, last_logits + n_vocab) - last_logits);
    }
    const double t1 = now_s();

    output.push_back(first);
    cursor_id = make_child(-1, first, ROLE_MAIN, "initial", runner.R);
    bool cont = true;
    if (on_token) cont = on_token(first);
    bool stopped = !cont || eos.count(first) || max_new == 1;

    if (!stopped) {
        events.push_back({cursor_id, (int) prompt_ids.size() - 1, runner.R, "initial"});
        draft_events();
    }

    std::vector<int> ro_rows;
    std::vector<int32_t> argmax;
    std::vector<float> logits;

    while (!stopped) {
        std::vector<int> active;
        active.reserve(nodes.size());
        for (const auto & [id, n] : nodes) {
            if (n.depth < runner.R) active.push_back(id);
        }
        if (active.empty()) die("2dsd: finalized tree has no executable cursor");
        std::sort(active.begin(), active.end(), [&](int a, int b) {
            const auto & na = nodes.at(a), & nb = nodes.at(b);
            return na.position != nb.position ? na.position < nb.position : na.node_id < nb.node_id;
        });

        bool all_fresh = (opts.stage == "stage1" && opts.d1 == runner.R);
        if (all_fresh) {
            for (int id : active) {
                if (nodes.at(id).depth != 0) { all_fresh = false; break; }
            }
        }
        if (all_fresh) {
            stats.calls += runner.R;
            stats.cells += (int) active.size() * runner.R;

            runner.advance_full(active, sampling, argmax, sampling ? &logits : nullptr);
            for (size_t i = 0; i < active.size(); ++i) {
                auto & node = nodes.at(active[i]);
                node.depth = runner.R;
                node.readouts[runner.R] = argmax[i];
                if (sampling) {
                    build_dist(logits.data() + i * n_vocab, node.dists[runner.R]);
                }
            }
        } else {
            std::vector<int> loops(active.size());
            for (size_t i = 0; i < active.size(); ++i) loops[i] = nodes.at(active[i]).depth;

            stats.calls++;
            stats.cells += (int) active.size();

            runner.advance_nodes(active, loops, sampling, ro_rows, argmax, sampling ? &logits : nullptr);
            for (int id : active) nodes.at(id).depth++;

            for (size_t r = 0; r < ro_rows.size(); ++r) {
                auto & node = nodes.at(active[ro_rows[r]]);
                node.readouts[node.depth] = argmax[r];
                if (sampling) {
                    build_dist(logits.data() + r * n_vocab, node.dists[node.depth]);
                }
            }
        }

        if (sampling) {
            stopped = verify_sampled(on_token);
            if (!stopped) {
                stage2_sampled(active);
                stage1_sampled();
                draft_events();
            }
        } else {
            stopped = verify_greedy(on_token);
            if (!stopped) {
                stage2_greedy(active);
                stage1_greedy();
                draft_events();
            }
        }
    }

    const double t2 = now_s();
    stats.generated = (int) output.size();
    stats.prefill_s = t1 - t0;
    stats.decode_s = t2 - t1;
    stats.S_count = (double) runner.R * std::max(0, stats.generated - 1) / std::max(1, stats.calls);
    stats.stage1_mean_progress = (double) stats.stage1_progress_tokens / std::max(1, stats.stage1_blocks);

    twodsd_result res;
    res.output_ids = std::move(output);
    res.stats = stats;
    reset_candidates();
    return res;
}
