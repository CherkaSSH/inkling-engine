// inkling: Inkling 2 Mini inference on the Intel Arc iGPU (Vulkan).
#include "chat.h"
#include "dspark.h"
#include "engine.h"
#include "sampler.h"
#include "server.h"
#include "tokenizer.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <string>

static const char * k_default_model = "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf";
static const char * k_default_dspark = "~/.lmstudio/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";

static void usage() {
    fprintf(stderr,
            "usage: inkling [options]\n"
            "  -m PATH         model GGUF (default %s)\n"
            "  -p TEXT         prompt (chat-formatted unless --raw)\n"
            "  -f FILE         read prompt from file\n"
            "  -i              interactive chat\n"
            "  -n N            max new tokens (default 512)\n"
            "  -c N            context size (default 16384)\n"
            "  --temp T        temperature (default 1.0, 0 = greedy)\n"
            "  --top-k K / --top-p P / --min-p P / --seed S\n"
            "  --effort E      thinking effort 0..0.99 (default 0.9)\n"
            "  --raw           feed the prompt as-is (special tokens parsed)\n"
            "  --bench         benchmark: --pp N prompt tokens, --tg N generated tokens\n"
            "  --logits FILE   write last-token logits of the prompt (f32) and exit\n"
            "  --tokens        print prompt token ids and exit\n"
            "  --profile       per-kernel GPU time for one decode step\n"
            "  --kbench        isolated kernel launch-shape sweep (development)\n"
            "  --ubatch N      prompt tokens per forward pass (1..1024, default 1024)\n"
            "  --kv TYPE       KV cache: f16 (default), tq4 / tq3 = TurboQuant 4 / 3 bit (3.8x / 4.9x smaller)\n"
            "  --dspark [PATH] enable DSpark speculative decoding (default %s)\n"
            "  --draft-n N     DSpark draft tokens per step (1..7, default 3)\n"
            "  --serve [HOST:]PORT  OpenAI-compatible server (/v1/chat/completions, /v1/completions, /v1/models)\n"
            "                  with prompt caching; -n sets the default max_tokens (default: rest of the context)\n"
            "  --cache-slots N prompt-cache checkpoints kept by the server (default 1; each holds the conv rings and\n"
            "                  the sliding-window KV, ~210 MiB with f16 KV, ~65 MiB with tq4)\n"
            "  -v              verbose\n",
            k_default_model, k_default_dspark);
}

static std::string expand(std::string p) {
    if (!p.empty() && p[0] == '~') p = std::string(getenv("HOME")) + p.substr(1);
    return p;
}

int main(int argc, char ** argv) {
    std::string model_path = k_default_model, dspark_path, prompt, logits_path, serve;
    int n_new = 512, n_ctx = 16384, pp = 512, tg = 128, ubatch = engine::MAX_T, draft_n = 3;
    bool n_new_set = false;
    int cache_slots = 1;
    kv_type kv = kv_type::f16;
    bool interactive = false, raw = false, bench = false, verbose = false, print_tokens = false, profile = false, kbench = false;
    double effort = 0.9;
    sampler_params sp;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(); exit(1); } return argv[++i]; };
        if (a == "-m") model_path = next();
        else if (a == "--dspark") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string p = argv[++i];
                dspark_path = (p == "auto") ? k_default_dspark : p;
            } else {
                dspark_path = k_default_dspark;
            }
        }
        else if (a == "--draft-n") draft_n = std::stoi(next());
        else if (a == "-p") prompt = next();
        else if (a == "-f") { FILE * f = fopen(next().c_str(), "rb"); if (!f) die("cannot open prompt file"); char buf[4096]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) prompt.append(buf, r); fclose(f); }
        else if (a == "-i") interactive = true;
        else if (a == "-n") { n_new = std::stoi(next()); n_new_set = true; }
        else if (a == "-c") n_ctx = std::stoi(next());
        else if (a == "--temp") sp.temp = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--min-p") sp.min_p = std::stof(next());
        else if (a == "--seed") sp.seed = std::stoull(next());
        else if (a == "--effort") effort = std::stod(next());
        else if (a == "--raw") raw = true;
        else if (a == "--bench") bench = true;
        else if (a == "--pp") pp = std::stoi(next());
        else if (a == "--tg") tg = std::stoi(next());
        else if (a == "--logits") logits_path = next();
        else if (a == "--tokens") print_tokens = true;
        else if (a == "--profile") profile = true;
        else if (a == "--kbench") kbench = true;
        else if (a == "--ubatch") ubatch = std::stoi(next());
        else if (a == "--kv") {
            const std::string k = next();
            if (k == "f16") kv = kv_type::f16;
            else if (k == "tq4") kv = kv_type::tq4;
            else if (k == "tq3") kv = kv_type::tq3;
            else die("--kv must be f16, tq4 or tq3");
        }
        else if (a == "--serve") serve = next();
        else if (a == "--cache-slots") cache_slots = std::stoi(next());
        else if (a == "-v") verbose = true;
        else { usage(); return 1; }
    }
    model_path = expand(model_path);
    if (!dspark_path.empty()) dspark_path = expand(dspark_path);
    if (draft_n < 1 || draft_n > dspark::MAX_DRAFT) die("--draft-n must be 1..%d", dspark::MAX_DRAFT);

    auto format_user = [&](const std::string & msg, bool first) {
        std::string s;
        if (first) s += "<|message_system|><|content_text|>Thinking effort level: " + effort_text(effort) + "<|end_message|>";
        s += "<|message_user|><|content_text|>" + msg + "<|end_message|>";
        return s;
    };

    if (print_tokens) {
        gguf_file f(model_path);
        tokenizer t;
        t.load(f);
        for (auto id : t.encode(raw ? prompt : format_user(prompt, true), true)) printf("%d ", id);
        printf("\n");
        return 0;
    }

    vk_context vk;
    vk.init(verbose);
    model M(model_path, vk, true);
    tokenizer tok;
    tok.load(*M.file);

    const int eff_ctx = bench ? std::max(n_ctx, pp + tg + 32) : n_ctx;
    engine E(M, vk, eff_ctx, kv, true);
    if (ubatch < 1 || ubatch > engine::MAX_T) die("--ubatch must be 1..%d", engine::MAX_T);
    E.ubatch = ubatch;

    std::unique_ptr<dspark> D;
    if (!dspark_path.empty()) {
        D = std::make_unique<dspark>(dspark_path, M, E, vk, eff_ctx, true);
    }

    if (!serve.empty()) {
        server_options so;
        const auto colon = serve.rfind(':');
        if (colon != std::string::npos) so.host = serve.substr(0, colon);
        so.port = std::stoi(serve.substr(colon == std::string::npos ? 0 : colon + 1));
        const auto slash = model_path.rfind('/');
        so.model_id = model_path.substr(slash == std::string::npos ? 0 : slash + 1);
        if (so.model_id.size() > 5 && so.model_id.ends_with(".gguf")) so.model_id.resize(so.model_id.size() - 5);
        so.effort = effort;
        so.sp = sp;
        so.max_tokens = n_new_set ? n_new : 0;
        so.cache_slots = std::max(0, cache_slots);
        so.draft_n = draft_n;
        return run_server(M, E, tok, so, D.get());
    }

    if (bench) {
        std::vector<int32_t> ids;
        auto base = tok.encode(
            "def quicksort(arr):\n"
            "    if len(arr) <= 1:\n"
            "        return arr\n"
            "    pivot = arr[len(arr) // 2]\n"
            "    left = [x for x in arr if x < pivot]\n"
            "    middle = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + middle + quicksort(right)\n\n",
            false);
        while ((int) ids.size() < pp) ids.insert(ids.end(), base.begin(), base.end());
        ids.resize(pp);

        auto inject_cb = [&](int p0, int cn) {
            if (D) D->inject(E.taps_addr(), E.tap_stride(), p0, cn);
        };

        // warm-up: pipelines of the batched, single-token, and DSpark paths
        E.prefill({ids.begin(), ids.begin() + std::min<size_t>(ids.size(), engine::MAX_T)}, inject_cb);
        if (D) {
            std::vector<int32_t> dt, vt;
            D->draft(ids[0], E.pos, draft_n, 0.0f, nullptr, dt);
            vt.push_back(ids[0]);
            vt.insert(vt.end(), dt.begin(), dt.end());
            E.forward(vt.data(), (int) vt.size(), true);
            D->inject(E.taps_addr(), E.tap_stride(), E.pos - (int) vt.size(), 1);
        } else {
            E.forward(&ids[0], 1, false);
        }
        E.reset();
        if (D) { D->reset(); D->timing = {}; }

        double t0 = now_s();
        const float * lg = E.prefill(ids, inject_cb);
        double t1 = now_s();
        sampler sm({0.0f});
        int32_t next = sm.sample(lg, M.hp.n_vocab);
        double t2 = now_s();
        E.timing = {};
        if (D) D->timing = {};
        double t_sample = 0;

        if (!D) {
            for (int i = 0; i < tg; ++i) {
                lg = E.forward(&next, 1, false);
                const double ts = now_s();
                next = sm.sample(lg, M.hp.n_vocab);
                t_sample += now_s() - ts;
            }
            double t3 = now_s();
            printf("pp%d: %.1f tok/s   tg%d: %.2f tok/s (%.1f ms/token)\n", pp, pp / (t1 - t0), tg, tg / (t3 - t2), (t3 - t2) * 1e3 / tg);
            printf("  per token: embed %.2f ms, record %.2f ms, gpu %.2f ms, sample %.2f ms\n", E.timing.embed * 1e3 / tg,
                   E.timing.record * 1e3 / tg, E.timing.gpu * 1e3 / tg, t_sample * 1e3 / tg);
        } else {
            std::vector<int32_t> dt, vt;
            int generated = 0, total_draft = 0, total_acc = 0, steps = 0;
            while (generated < tg) {
                const int K = std::min(draft_n, tg - generated);
                const int p0 = E.pos;
                D->draft(next, p0, K, 0.0f, nullptr, dt);
                vt.resize(K + 1);
                vt[0] = next;
                for (int s = 0; s < K; ++s) vt[s + 1] = dt[s];
                const float * all_lg = E.forward(vt.data(), K + 1, true);
                const double ts = now_s();
                int32_t bonus = -1;
                const int n_acc = sm.verify_draft(all_lg, M.hp.n_vocab, K, dt.data(), nullptr, bonus);
                t_sample += now_s() - ts;
                const int n_commit = n_acc + 1;
                E.pos = p0 + n_commit;
                D->inject(E.taps_addr(), E.tap_stride(), p0, n_commit);
                total_draft += K;
                total_acc += n_acc;
                generated += n_commit;
                ++steps;
                next = bonus;
            }
            double t3 = now_s();
            printf("pp%d: %.1f tok/s   tg%d (dspark n=%d): %.2f tok/s (%.1f ms/token, %.2f tok/step, %.1f%% acc)\n",
                   pp, pp / (t1 - t0), generated, draft_n, generated / (t3 - t2), (t3 - t2) * 1e3 / generated,
                   (double) generated / std::max(1, steps), 100.0 * total_acc / std::max(1, total_draft));
            printf("  per step (%d steps): draft %.2f ms, target %.2f ms, inject %.2f ms, verify %.2f ms\n", steps,
                   D->timing.draft_s * 1e3 / steps, (E.timing.embed + E.timing.record + E.timing.gpu) * 1e3 / steps,
                   D->timing.inject_s * 1e3 / steps, t_sample * 1e3 / steps);
        }
        return 0;
    }

    if (kbench) {
        E.kbench();
        return 0;
    }
    if (profile) {
        auto report = [&](const char * title) {
            std::map<std::string, std::pair<double, int>> agg;
            double total = 0;
            for (auto & [n, ms] : E.prof) { agg[n].first += ms; agg[n].second++; total += ms; }
            std::vector<std::pair<std::string, std::pair<double, int>>> v(agg.begin(), agg.end());
            std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.second.first > b.second.first; });
            printf("== %s\n", title);
            for (auto & [n, x] : v) printf("%-28s %8.3f ms  %4d calls  %6.1f us/call\n", n.c_str(), x.first, x.second, x.first * 1e3 / x.second);
            printf("total %.2f ms (%zu dispatches; timestamps serialize, so this exceeds the real step time)\n", total, E.prof.size());
            E.prof.clear();
        };
        std::vector<int32_t> chunk;
        auto base = tok.encode("The quick brown fox jumps over the lazy dog. ", false);
        while ((int) chunk.size() < E.ubatch) chunk.insert(chunk.end(), base.begin(), base.end());
        chunk.resize(E.ubatch);
        E.forward(chunk.data(), E.ubatch, false);   // warm both paths
        E.forward(chunk.data(), 1, false);
        E.profile = true;
        E.forward(chunk.data(), 1, false);
        report("decode step (1 token)");
        E.forward(chunk.data(), E.ubatch, false);
        char title[64];
        snprintf(title, sizeof title, "prefill chunk (%d tokens)", E.ubatch);
        report(title);
        return 0;
    }

    if (!logits_path.empty()) {
        auto ids = tok.encode(raw ? prompt : format_user(prompt, true), true);
        const float * lg = E.prefill(ids);
        FILE * f = fopen(logits_path.c_str(), "wb");
        fwrite(lg, 4, M.hp.n_vocab, f);
        fclose(f);
        int best = (int) (std::max_element(lg, lg + M.hp.n_vocab) - lg);
        fprintf(stderr, "%zu prompt tokens, argmax %d '%s' (%.4f)\n", ids.size(), best, tok.decode(best).c_str(), lg[best]);
        return 0;
    }

    sampler sm(sp);
    const int32_t end_sampling = tok.find("<|content_model_end_sampling|>");
    auto generate = [&](const std::vector<int32_t> & ids) {
        double t0 = now_s();
        const float * lg = E.prefill(ids, [&](int p0, int cn) {
            if (D) D->inject(E.taps_addr(), E.tap_stride(), p0, cn);
        });
        double t1 = now_s();
        int n = 0, total_draft = 0, total_acc = 0, spec_steps = 0;

        if (!D) {
            for (; n < n_new; ++n) {
                int32_t next = sm.sample(lg, M.hp.n_vocab);
                if (next == tok.eos || next == end_sampling) break;
                fputs(tok.decode(next).c_str(), stdout);
                fflush(stdout);
                if (E.pos >= E.n_ctx) break;
                lg = E.forward(&next, 1, false);
            }
        } else if (n_new > 0) {
            int32_t anchor = sm.sample(lg, M.hp.n_vocab);
            if (anchor != tok.eos && anchor != end_sampling) {
                fputs(tok.decode(anchor).c_str(), stdout);
                fflush(stdout);
                ++n;
                std::vector<int32_t> dt, vt;
                std::vector<dspark_draw> draws;
                float uniforms[dspark::MAX_DRAFT];
                while (n < n_new && E.pos < E.n_ctx) {
                    const int room_ctx = E.n_ctx - E.pos - 1;
                    const int room_gen = n_new - n;
                    const int K = std::min({draft_n, room_ctx, room_gen - 1});
                    const int p0 = E.pos;
                    if (K <= 0) {
                        lg = E.forward(&anchor, 1, false);
                        D->inject(E.taps_addr(), E.tap_stride(), p0, 1);
                        anchor = sm.sample(lg, M.hp.n_vocab);
                        if (anchor == tok.eos || anchor == end_sampling) break;
                        fputs(tok.decode(anchor).c_str(), stdout);
                        fflush(stdout);
                        ++n;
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
                    const int n_acc = sm.verify_draft(all_lg, M.hp.n_vocab, K, dt.data(),
                                                      sm.temp() > 0.0f ? draws.data() : nullptr, bonus);
                    total_draft += K;
                    total_acc += n_acc;
                    ++spec_steps;

                    int stop_at = -1;
                    for (int s = 0; s < n_acc; ++s) {
                        if (dt[s] == tok.eos || dt[s] == end_sampling) { stop_at = s; break; }
                        fputs(tok.decode(dt[s]).c_str(), stdout);
                        ++n;
                        if (n >= n_new) { stop_at = s; break; }
                    }
                    fflush(stdout);

                    const int n_commit = (stop_at >= 0) ? (stop_at + 1) : (n_acc + 1);
                    E.pos = p0 + n_commit;
                    D->inject(E.taps_addr(), E.tap_stride(), p0, n_commit);

                    if (stop_at >= 0) break;
                    if (bonus == tok.eos || bonus == end_sampling) break;
                    fputs(tok.decode(bonus).c_str(), stdout);
                    fflush(stdout);
                    ++n;
                    anchor = bonus;
                }
            }
        }
        double t2 = now_s();
        if (D && spec_steps > 0) {
            fprintf(stderr, "\n[prompt %zu tok, %.1f tok/s | gen %d tok, %.2f tok/s (spec %.2f tok/step, %.1f%% acc)]\n",
                    ids.size(), ids.size() / std::max(1e-9, t1 - t0), n, n / std::max(1e-9, t2 - t1),
                    (double) (total_acc + spec_steps) / spec_steps, 100.0 * total_acc / std::max(1, total_draft));
        } else {
            fprintf(stderr, "\n[prompt %zu tok, %.1f tok/s | gen %d tok, %.2f tok/s]\n", ids.size(), ids.size() / (t1 - t0), n,
                    n / std::max(1e-9, t2 - t1));
        }
    };

    if (!interactive) {
        if (prompt.empty()) { usage(); return 1; }
        generate(tok.encode(raw ? prompt : format_user(prompt, true), true));
        return 0;
    }
    // interactive chat: the model's reply stays in the KV cache, only the new user turn is appended
    bool first = true;
    std::string line;
    while (true) {
        fprintf(stderr, "\n> ");
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        std::string s = format_user(line, first);
        if (!first) s = "<|content_model_end_sampling|>" + s;
        first = false;
        generate(tok.encode(s, true));
    }
    return 0;
}
