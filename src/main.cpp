// inkling: Inkling 2 Mini inference on the Intel Arc iGPU (Vulkan).
#include "chat.h"
#include "dspark.h"
#include "engine.h"
#include "generate.h"
#include "sampler.h"
#include "server.h"
#include "tokenizer.h"
#include "twodsd.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>

static const char * k_default_model = "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf";
static const char * k_default_dspark = "~/.lmstudio/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";
static const char * k_default_2dsd_hub = "~/.cache/huggingface/hub/models--minseo25--2dsd-inkling-2-mini-varloop-dspark-drafter/snapshots";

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
            "  --requant-attn  requantize Q8_0 attention weights to Q4_K at load time (faster decode on IQ1_S)\n"
            "  --mem SIZE      total memory limit (e.g. 20G, 18000M, 16.5G): reserves exact KV cache & runtime first,\n"
            "                  pins highest-priority MoE layers, and streams the rest from SSD via O_DIRECT LRU cache\n"
            "  --stream [MiB]  stream MoE experts through a GPU LRU cache (default: auto when model exceeds GPU heap;\n"
            "                  without MiB streams all MoE layers via a 4096 MiB cache; with MiB sets total MoE GPU budget)\n"
            "  --no-stream     disable automatic MoE streaming (require all weights resident on GPU)\n"
            "  --stream-tail-skip K     opt-in approximate decode: skip missed experts at router ranks 8-K..7 (0..7, default 0)\n"
            "  --stream-standin BUDGET  opt-in approximate decode: substitute resident expert if weight*logit_gap <= BUDGET (default 0)\n"
            "  --dspark [PATH] enable DSpark speculative decoding (default %s)\n"
            "  --draft-n N     DSpark draft tokens per step (1..7, default 3)\n"
            "  --2dsd [DIR|none] enable 2DSD two-dimensional speculative decoding (default: auto HF cache snapshot;\n"
            "                  'none' runs depth-only 2DSD without a drafter)\n"
            "  --2dsd-stage S  2DSD schedule: stage1, stage2a, or stage2b (default stage2b)\n"
            "  --2dsd-k N      2DSD block width including anchor (default 8 with drafter, 1 without)\n"
            "  --2dsd-d1 D     2DSD Stage 1 review depth in 1..R (default 1)\n"
            "  --2dsd-d2 D     2DSD Stage 2 review depth in d1+1..R-1 (default 2)\n"
            "  --2dsd-conf P   2DSD DSpark confidence cutoff in [0, 1] (default 0 = off; 0.45 recommended)\n"
            "  --2dsd-vocab N  2DSD drafter hot-vocab size (default 32768, 0 = full vocab; 100%% lossless)\n"
            "  --2dsd-q4 / --2dsd-q8  2DSD drafter backbone quantization (default q4; q8 = full Q8_0)\n"
            "  --2dsd-no-frozen  drop d1-rejected suffix instead of freezing (greedy stage1 only)\n"
            "  --2dsd-gate G   2DSD Stage 2 sampling gate: argmax (default) or threshold in [0, 1)\n"
            "  --serve [HOST:]PORT  OpenAI-compatible server (/v1/chat/completions, /v1/completions, /v1/models)\n"
            "                  with prompt caching; -n sets the default max_tokens (default: rest of the context)\n"
            "  --cache-slots N prompt-cache checkpoints kept by the server (default 1; each holds the conv rings and\n"
            "                  the sliding-window KV, ~210 MiB with f16 KV, ~65 MiB with tq4)\n"
            "  --idle-unload S unload MoE experts after S seconds of server inactivity (default: 300s when streaming, 0 = off)\n"
            "  --no-warmup     skip server startup warmup (compile Vulkan pipelines lazily on first request)\n"
            "  -v              verbose\n",
            k_default_model, k_default_dspark);
}

static std::string expand(std::string p) {
    if (!p.empty() && p[0] == '~') p = std::string(getenv("HOME")) + p.substr(1);
    return p;
}

static std::string find_default_2dsd_dir() {
    namespace fs = std::filesystem;
    const fs::path base = expand(k_default_2dsd_hub);
    if (fs::exists(base) && fs::is_directory(base)) {
        for (const auto & ent : fs::directory_iterator(base)) {
            if (!ent.is_directory()) continue;
            if (fs::exists(ent.path() / "config.json") && fs::exists(ent.path() / "model.safetensors")) {
                return ent.path().string();
            }
        }
    }
    die("--2dsd: no drafter found under %s (pass --2dsd PATH or --2dsd none)", base.c_str());
}

static bool is_uint(const char * s) {
    if (!s || !*s) return false;
    for (; *s; ++s) if (*s < '0' || *s > '9') return false;
    return true;
}

static int64_t parse_mem_bytes(const std::string & s) {
    char * end = nullptr;
    const double val = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || val <= 0.0) die("--mem: invalid size '%s' (expected e.g. 20G or 18000M)", s.c_str());
    std::string suf(end);
    for (char & c : suf) c = (char) std::tolower((unsigned char) c);
    double mult = 1073741824.0;   // bare number defaults to GiB
    if (suf.empty() || suf == "g" || suf == "gb" || suf == "gib") mult = 1073741824.0;
    else if (suf == "m" || suf == "mb" || suf == "mib") mult = 1048576.0;
    else if (suf == "k" || suf == "kb" || suf == "kib") mult = 1024.0;
    else if (suf == "b") mult = 1.0;
    else die("--mem: unknown unit '%s' in '%s'", suf.c_str(), s.c_str());
    return (int64_t) (val * mult);
}

int main(int argc, char ** argv) {
    std::string model_path = k_default_model, dspark_path, twodsd_dir, prompt, logits_path, serve;
    bool use_2dsd = false, twodsd_k_set = false, twodsd_q4 = true;
    int twodsd_vocab = 32768;
    twodsd_options topts;
    int n_new = 512, n_ctx = 16384, pp = 512, tg = 128, ubatch = engine::MAX_T, draft_n = 3;
    bool n_new_set = false;
    int cache_slots = 1;
    int idle_unload_s = -1;
    int stream_tail_skip = 0;
    float stream_standin = 0.0f;
    kv_type kv = kv_type::f16;
    bool interactive = false, raw = false, bench = false, verbose = false, print_tokens = false, profile = false, kbench = false,
         warmup = true;
    model_options mopts;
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
        else if (a == "--2dsd") {
            use_2dsd = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                twodsd_dir = argv[++i];
            } else {
                twodsd_dir = "auto";
            }
        }
        else if (a == "--2dsd-stage") topts.stage = next();
        else if (a == "--2dsd-k") { topts.k = std::stoi(next()); twodsd_k_set = true; }
        else if (a == "--2dsd-d1") topts.d1 = std::stoi(next());
        else if (a == "--2dsd-d2") topts.d2 = std::stoi(next());
        else if (a == "--2dsd-conf") topts.draft_confidence = std::stof(next());
        else if (a == "--2dsd-vocab") twodsd_vocab = std::stoi(next());
        else if (a == "--2dsd-q4") twodsd_q4 = true;
        else if (a == "--2dsd-q8") twodsd_q4 = false;
        else if (a == "--2dsd-no-frozen") topts.frozen_suffix = false;
        else if (a == "--2dsd-gate") {
            std::string g = next();
            if (g == "argmax") topts.stage2_gate_tau = -1.0f;
            else topts.stage2_gate_tau = std::stof(g);
        }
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
        else if (a == "--requant-attn") mopts.requant_attn = true;
        else if (a == "--mem") mopts.mem_limit_bytes = parse_mem_bytes(next());
        else if (a == "--stream") {
            if (i + 1 < argc && is_uint(argv[i + 1])) {
                mopts.moe_cache_mib = std::stoll(argv[++i]);
                mopts.stream_all = false;
            } else {
                mopts.moe_cache_mib = 4096;
                mopts.stream_all = true;
            }
        }
        else if (a == "--no-stream") { mopts.moe_cache_mib = 0; mopts.stream_all = false; }
        else if (a == "--stream-tail-skip") stream_tail_skip = std::stoi(next());
        else if (a == "--stream-standin") stream_standin = std::stof(next());
        else if (a == "--serve") serve = next();
        else if (a == "--cache-slots") cache_slots = std::stoi(next());
        else if (a == "--idle-unload") idle_unload_s = std::stoi(next());
        else if (a == "--no-warmup") warmup = false;
        else if (a == "-v") verbose = true;
        else { usage(); return 1; }
    }
    model_path = expand(model_path);
    if (!dspark_path.empty()) dspark_path = expand(dspark_path);
    if (use_2dsd) {
        if (!dspark_path.empty()) die("--2dsd and --dspark cannot be used together");
        if (!serve.empty()) die("--2dsd is not supported with --serve yet");
        if (twodsd_dir == "none") {
            twodsd_dir.clear();
            if (!twodsd_k_set) topts.k = 1;
            if (topts.k != 1) die("--2dsd none requires --2dsd-k 1 (no drafter loaded)");
        } else {
            if (twodsd_dir == "auto" || twodsd_dir.empty()) twodsd_dir = find_default_2dsd_dir();
            else twodsd_dir = expand(twodsd_dir);
        }
        if (topts.k < 1 || topts.k > twodsd_drafter::MAX_BLOCK) die("--2dsd-k must be 1..%d", twodsd_drafter::MAX_BLOCK);
        if (topts.draft_confidence < 0.0f || topts.draft_confidence > 1.0f) die("--2dsd-conf must be in [0, 1]");
        if (topts.stage2_gate_tau >= 1.0f) die("--2dsd-gate must be 'argmax' or in [0, 1)");
    }
    if (draft_n < 1 || draft_n > dspark::MAX_DRAFT) die("--draft-n must be 1..%d", dspark::MAX_DRAFT);
    if (stream_tail_skip < 0 || stream_tail_skip > 7) die("--stream-tail-skip must be 0..7");
    if (stream_standin < 0.0f) die("--stream-standin must be >= 0");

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

    const int eff_ctx = bench ? std::max(n_ctx, pp + tg + 32) : n_ctx;
    mopts.n_ctx = eff_ctx;
    mopts.kv_code_bytes = kv == kv_type::f16 ? 256 : kv == kv_type::tq4 ? 68 : 52;
    mopts.cache_slots = serve.empty() ? 0 : std::max(0, cache_slots);
    mopts.with_dspark = !dspark_path.empty() || (use_2dsd && !twodsd_dir.empty());

    vk_context vk;
    vk.init(verbose);
    model M(model_path, vk, true, mopts);
    tokenizer tok;
    tok.load(*M.file);

    engine E(M, vk, eff_ctx, kv, true);
    if (ubatch < 1 || ubatch > engine::MAX_T) die("--ubatch must be 1..%d", engine::MAX_T);
    E.ubatch = ubatch;
    E.stream_tail_skip = stream_tail_skip;
    E.stream_standin = stream_standin;

    std::unique_ptr<dspark> D;
    if (!dspark_path.empty()) {
        D = std::make_unique<dspark>(dspark_path, M, E, vk, eff_ctx, true);
    }

    std::unique_ptr<twodsd_drafter> D2;
    std::unique_ptr<twodsd_runner> R2;
    if (use_2dsd) {
        if (!twodsd_dir.empty() && topts.k > 1) {
            D2 = std::make_unique<twodsd_drafter>(twodsd_dir, M, E, vk, eff_ctx, true, twodsd_vocab, twodsd_q4);
        }
        const auto ro_depths = twodsd_readout_depths(topts, M.hp.n_passes);
        const std::vector<int> empty_layers;
        R2 = std::make_unique<twodsd_runner>(
            M, E, vk, ro_depths, D2 ? D2->feature_layers : empty_layers, D2 ? D2->final_feature : false, true);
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
        so.idle_unload_s = idle_unload_s;
        so.warmup = warmup;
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

        if (R2) {
            sampler_params bench_sp;
            bench_sp.temp = 0.0f;
            twodsd_executor exec(*R2, D2.get(), topts, bench_sp, M.hp.n_vocab);
            // Warm up pipelines
            std::vector<int32_t> warm_ids(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 64));
            exec.generate(warm_ids, 16, {});

            R2->timing = {};
            if (D2) D2->timing = {};
            E.timing = {};
            M.moe_stats = {};

            const twodsd_result res = exec.generate(ids, tg + 1, {});
            const auto & st = res.stats;
            const int dec_tok = std::max(1, st.generated - 1);
            const double pp_tps = pp / std::max(1e-9, st.prefill_s);
            const double tg_tps = dec_tok / std::max(1e-9, st.decode_s);
            printf("pp%d: %.1f tok/s   tg%d (2dsd %s k=%d d1=%d", pp, pp_tps, dec_tok, topts.stage.c_str(), topts.k, topts.d1);
            if (topts.stage != "stage1") printf(" d2=%d", topts.d2);
            if (topts.draft_confidence > 0.0f) printf(" conf=%.2f", topts.draft_confidence);
            printf("): %.2f tok/s (%.1f ms/token, S=%.2fx, %.1f cells/call, %d calls)\n",
                   tg_tps, st.decode_s * 1e3 / dec_tok, st.S_count,
                   (double) st.cells / std::max(1, st.calls), st.calls);
            printf("  commit: main=%d frozen=%d fork=%d bonus=%d | s1_prog=%.2f | promo=%d (reused=%d) | forks=%d | peak_nodes=%d\n",
                   st.commit_main, st.commit_frozen, st.commit_fork, st.commit_bonus,
                   st.stage1_mean_progress, st.promotions, st.promotion_reused_tokens, st.forks, R2->timing.peak_live_nodes);
            printf("  timing: target %.1f ms (%.2f ms/call), commit %.1f ms, span %.1f ms",
                   R2->timing.advance_s * 1e3, R2->timing.advance_s * 1e3 / std::max(1, st.calls),
                   R2->timing.commit_s * 1e3, R2->timing.span_s * 1e3);
            if (D2) {
                printf(", draft %.1f ms (%d batches, %d leaves, %d/%d cut), ctx %.1f ms",
                       D2->timing.draft_s * 1e3, st.drafter_batches, st.drafter_calls,
                       st.draft_slots_cut, st.draft_slots + st.draft_slots_cut, D2->timing.extend_s * 1e3);
            }
            printf("\n");
            return 0;
        }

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

        E.timing = {};
        M.moe_stats = {};
        double t0 = now_s();
        const float * lg = E.prefill(ids, inject_cb);
        double t1 = now_s();
        const auto pp_timing = E.timing;
        const auto pp_moe = M.moe_stats;
        sampler sm({0.0f});
        int32_t next = sm.sample(lg, M.hp.n_vocab);
        double t2 = now_s();
        E.timing = {};
        M.moe_stats = {};
        if (D) D->timing = {};
        double t_sample = 0;

        auto print_moe_stats = [&](const char * label, const model::moe_cache_stats_t & st, int n_tok) {
            if (!M.has_streamed()) return;
            const uint64_t tot = st.hits + st.misses;
            const double mb = st.bytes_io / 1048576.0;
            const double mb_tok = n_tok > 0 ? mb / n_tok : 0.0;
            const double eff_mbs = st.stream_s > 1e-9 ? mb / st.stream_s : 0.0;
            const double io_mbs = st.io_s > 1e-9 ? mb / st.io_s : 0.0;
            const double ovh_ms = std::max(0.0, st.stream_s - st.io_s - st.repack_s) * 1e3 / std::max(1, n_tok);
            printf("  %s moe: %.1f%% hit (%llu/%llu) | %.1f MiB (%.2f MiB/tok) | io %.2f ms (%.0f MiB/s), repack %.2f ms, ovh %.2f ms (eff %.0f MiB/s)",
                   label, tot ? 100.0 * st.hits / tot : 0.0,
                   (unsigned long long) st.hits, (unsigned long long) tot, mb, mb_tok,
                   st.io_s * 1e3 / std::max(1, n_tok), io_mbs,
                   st.repack_s * 1e3 / std::max(1, n_tok), ovh_ms, eff_mbs);
            if (st.prefetch_issued > 0) {
                printf(" | pref %llu/%llu (%.0f%%)", (unsigned long long) st.prefetch_hits,
                       (unsigned long long) st.prefetch_issued, 100.0 * st.prefetch_hits / st.prefetch_issued);
            }
            if (st.skipped > 0) printf(" | skip %llu", (unsigned long long) st.skipped);
            if (st.standins > 0) printf(" | sub %llu", (unsigned long long) st.standins);
            printf("\n");
        };

        if (!D) {
            for (int i = 0; i < tg; ++i) {
                lg = E.forward(&next, 1, false);
                const double ts = now_s();
                next = sm.sample(lg, M.hp.n_vocab);
                t_sample += now_s() - ts;
            }
            double t3 = now_s();
            printf("pp%d: %.1f tok/s   tg%d: %.2f tok/s (%.1f ms/token)\n", pp, pp / (t1 - t0), tg, tg / (t3 - t2), (t3 - t2) * 1e3 / tg);
            if (M.has_streamed()) {
                printf("  pp%d: gpu_exec %.1f ms, gpu_sync %.1f ms (%d syncs), stream %.1f ms\n", pp,
                       pp_timing.gpu_exec * 1e3, pp_timing.gpu_sync * 1e3, pp_timing.syncs, pp_timing.stream * 1e3);
                print_moe_stats("pp", pp_moe, pp);
                printf("  tg per token: embed %.2f ms, record %.2f ms, gpu_exec %.2f ms, gpu_sync %.2f ms (%.1f syncs), stream %.2f ms, sample %.2f ms\n",
                       E.timing.embed * 1e3 / tg, E.timing.record * 1e3 / tg,
                       E.timing.gpu_exec * 1e3 / tg, E.timing.gpu_sync * 1e3 / tg, (double) E.timing.syncs / tg,
                       E.timing.stream * 1e3 / tg, t_sample * 1e3 / tg);
                print_moe_stats("tg", M.moe_stats, tg);
            } else {
                printf("  per token: embed %.2f ms, record %.2f ms, gpu %.2f ms, sample %.2f ms\n", E.timing.embed * 1e3 / tg,
                       E.timing.record * 1e3 / tg, E.timing.gpu * 1e3 / tg, t_sample * 1e3 / tg);
            }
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
            if (M.has_streamed()) {
                printf("  per step (%d steps): draft %.2f ms, target %.2f ms (gpu_exec %.2f, gpu_sync %.2f, stream %.2f ms), inject %.2f ms, verify %.2f ms\n", steps,
                       D->timing.draft_s * 1e3 / steps,
                       (E.timing.embed + E.timing.record + E.timing.gpu + E.timing.stream) * 1e3 / steps,
                       E.timing.gpu_exec * 1e3 / steps, E.timing.gpu_sync * 1e3 / steps,
                       E.timing.stream * 1e3 / steps, D->timing.inject_s * 1e3 / steps, t_sample * 1e3 / steps);
                print_moe_stats("tg", M.moe_stats, generated);
            } else {
                printf("  per step (%d steps): draft %.2f ms, target %.2f ms, inject %.2f ms, verify %.2f ms\n", steps,
                       D->timing.draft_s * 1e3 / steps, (E.timing.embed + E.timing.record + E.timing.gpu) * 1e3 / steps,
                       D->timing.inject_s * 1e3 / steps, t_sample * 1e3 / steps);
            }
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
    std::unique_ptr<twodsd_executor> exec2d;
    if (R2) exec2d = std::make_unique<twodsd_executor>(*R2, D2.get(), topts, sp, M.hp.n_vocab);
    std::vector<int32_t> chat_history;

    auto generate = [&](const std::vector<int32_t> & ids) {
        if (exec2d) {
            std::unordered_set<int32_t> eos_set;
            if (tok.eos >= 0) eos_set.insert(tok.eos);
            if (end_sampling >= 0) eos_set.insert(end_sampling);
            std::vector<int32_t> run_ids;
            if (interactive) {
                chat_history.insert(chat_history.end(), ids.begin(), ids.end());
                run_ids = chat_history;
            } else {
                run_ids = ids;
            }
            R2->timing = {};
            if (D2) D2->timing = {};
            M.moe_stats = {};
            const twodsd_result r = exec2d->generate(run_ids, n_new, eos_set, [&](int32_t t) {
                if (!eos_set.count(t)) {
                    fputs(tok.decode(t).c_str(), stdout);
                    fflush(stdout);
                }
                return true;
            });
            if (interactive) {
                for (int32_t t : r.output_ids) {
                    if (!eos_set.count(t)) chat_history.push_back(t);
                }
            }
            const auto & st = r.stats;
            const int n_out = (int) r.output_ids.size() - ((!r.output_ids.empty() && eos_set.count(r.output_ids.back())) ? 1 : 0);
            fprintf(stderr,
                    "\n[prompt %zu tok, %.1f tok/s | gen %d tok, %.2f tok/s (2dsd %s k=%d S=%.2fx, %.1f cells/call, %d calls, m=%d f=%d k=%d b=%d)]\n",
                    run_ids.size(), run_ids.size() / std::max(1e-9, st.prefill_s), n_out,
                    std::max(1, st.generated - 1) / std::max(1e-9, st.decode_s),
                    topts.stage.c_str(), topts.k, st.S_count,
                    (double) st.cells / std::max(1, st.calls), st.calls,
                    st.commit_main, st.commit_frozen, st.commit_fork, st.commit_bonus);
            return;
        }
        double t0 = now_s();
        const float * lg = E.prefill(ids, [&](int p0, int cn) {
            if (D) D->inject(E.taps_addr(), E.tap_stride(), p0, cn);
        });
        double t1 = now_s();
        E.timing = {};
        M.moe_stats = {};
        const decode_result r = decode_tokens(
            E, D.get(), draft_n, sm, M.hp.n_vocab, tok.eos, end_sampling, n_new, lg,
            [&](int32_t t, const float *) {
                fputs(tok.decode(t).c_str(), stdout);
                fflush(stdout);
                return true;
            });
        double t2 = now_s();
        if (D && r.spec_steps > 0) {
            fprintf(stderr, "\n[prompt %zu tok, %.1f tok/s | gen %d tok, %.2f tok/s (spec %.2f tok/step, %.1f%% acc)",
                    ids.size(), ids.size() / std::max(1e-9, t1 - t0), r.generated, r.generated / std::max(1e-9, t2 - t1),
                    (double) (r.draft_accepted + r.spec_steps) / r.spec_steps,
                    100.0 * r.draft_accepted / std::max(1, r.draft_proposed));
        } else {
            fprintf(stderr, "\n[prompt %zu tok, %.1f tok/s | gen %d tok, %.2f tok/s", ids.size(),
                    ids.size() / std::max(1e-9, t1 - t0), r.generated, r.generated / std::max(1e-9, t2 - t1));
        }
        if (M.has_streamed() && (M.moe_stats.hits + M.moe_stats.misses) > 0) {
            const uint64_t tot = M.moe_stats.hits + M.moe_stats.misses;
            const double mb = M.moe_stats.bytes_io / 1048576.0;
            const double eff_mbs = M.moe_stats.stream_s > 1e-9 ? mb / M.moe_stats.stream_s : 0.0;
            const int nt = std::max(1, r.generated);
            fprintf(stderr, " | moe %.1f%% hit, %.1f MiB/tok, %.0f MiB/s (gpu %.1f+%.1fms, io %.1fms, rep %.1fms)",
                    100.0 * M.moe_stats.hits / tot, mb / nt, eff_mbs,
                    E.timing.gpu_exec * 1e3 / nt, E.timing.gpu_sync * 1e3 / nt,
                    M.moe_stats.io_s * 1e3 / nt, M.moe_stats.repack_s * 1e3 / nt);
            if (M.moe_stats.skipped > 0) fprintf(stderr, ", skip %llu", (unsigned long long) M.moe_stats.skipped);
            if (M.moe_stats.standins > 0) fprintf(stderr, ", sub %llu", (unsigned long long) M.moe_stats.standins);
        }
        fprintf(stderr, "]\n");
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
