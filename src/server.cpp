#include "server.h"

#include "chat.h"
#include "dspark.h"
#include "engine.h"
#include "tokenizer.h"
#include "util.h"

#include <httplib.h>

#include <algorithm>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>

using ojson = nlohmann::ordered_json;

namespace {

std::string dump(const ojson & j) { return j.dump(-1, ' ', false, ojson::error_handler_t::replace); }

std::string random_id(const char * prefix) {
    static std::mt19937_64 rng{std::random_device{}()};
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    char b[32];
    snprintf(b, sizeof b, "%016llx", (unsigned long long) rng());
    return std::string(prefix) + b;
}

struct gen_params {
    int max_tokens = 0;
    sampler_params sp;
    std::vector<std::string> stop;
};

struct gen_stats {
    int prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0;
    int draft_proposed = 0, draft_accepted = 0, spec_steps = 0;
    std::string finish = "stop";
    double t_prompt = 0, t_gen = 0;
};

// The engine plus the prompt cache; one request at a time (lock mu).
//
// toks are the tokens whose state is in the engine (positions [0, E.pos)); cell_toks[p] is the token whose K/V
// was last written to full-attention cell p (cells past E.pos keep older sequences). A request reuses state:
//  - extend: toks is a prefix of the request, only the new tokens are evaluated;
//  - small rollback into the decoded tail: decode steps write every position's conv history, and the ring and the
//    sliding-window cells still hold positions >= pos - 13, so pos can simply move back;
//  - checkpoint: the deepest saved state (taken at the end of earlier prompts) that is a prefix of the request and
//    whose full-attention cells are still intact, i.e. the usual follow-up chat turn where the client re-sends the
//    conversation without the reasoning, or an edited / regenerated last message;
//  - otherwise start over.
class session {
public:
    session(model & m, engine & e, dspark * d, int draft_n_, tokenizer & t, int n_slots)
        : M(m), E(e), D(d), draft_n(draft_n_), tok(t), ckpts(n_slots) {
        end_sampling = tok.find("<|content_model_end_sampling|>");
    }
    std::mutex mu;

    // Runs the prompt and samples until a stop token, max_tokens, or on_token returning false. on_token gets each
    // generated token (not the end-of-sampling token).
    gen_stats generate(const std::vector<int32_t> & ids, const gen_params & g, const std::function<bool(int32_t)> & on_token) {
        gen_stats st;
        st.prompt_tokens = (int) ids.size();
        const double t0 = now_s();
        const float * lg = eval_prompt(ids, st.cached_tokens);
        const double t1 = now_s();
        sampler sm(g.sp);
        int n = 0;

        if (!D) {
            while (true) {
                if (n >= g.max_tokens) { st.finish = "length"; break; }
                const int32_t next = sm.sample(lg, M.hp.n_vocab);
                if (next == tok.eos || next == end_sampling) break;
                ++n;
                if (!on_token(next)) break;
                if (E.pos >= E.n_ctx) { st.finish = "length"; break; }
                set_cell(E.pos, next);
                lg = E.forward(&next, 1, false);
                toks.push_back(next);
            }
            last_logits.assign(lg, lg + M.hp.n_vocab);
        } else {
            // Speculative decoding with DSpark
            std::vector<int32_t> draft_toks, verify_toks;
            std::vector<dspark_draw> draws;
            float uniforms[dspark::MAX_DRAFT];

            if (n >= g.max_tokens) {
                st.finish = "length";
                last_logits.assign(lg, lg + M.hp.n_vocab);
            } else {
                int32_t anchor = sm.sample(lg, M.hp.n_vocab);
                if (anchor == tok.eos || anchor == end_sampling) {
                    last_logits.assign(lg, lg + M.hp.n_vocab);
                } else {
                    ++n;
                    bool keep_going = on_token(anchor);
                    if (keep_going && n >= g.max_tokens) { st.finish = "length"; keep_going = false; }
                    if (keep_going && E.pos >= E.n_ctx) { st.finish = "length"; keep_going = false; }
                    if (!keep_going) {
                        last_logits.assign(lg, lg + M.hp.n_vocab);
                    } else {
                        while (true) {
                            const int room_ctx = E.n_ctx - E.pos - 1;
                            const int room_gen = g.max_tokens - n;
                            const int K = std::min({draft_n, room_ctx, room_gen - 1});
                            const int p0 = E.pos;
                            if (K <= 0) {
                                set_cell(p0, anchor);
                                lg = E.forward(&anchor, 1, false);
                                D->inject(E.taps_addr(), E.tap_stride(), p0, 1);
                                toks.push_back(anchor);
                                if (n >= g.max_tokens) { st.finish = "length"; break; }
                                anchor = sm.sample(lg, M.hp.n_vocab);
                                if (anchor == tok.eos || anchor == end_sampling) break;
                                ++n;
                                if (!on_token(anchor)) break;
                                if (n >= g.max_tokens) { st.finish = "length"; break; }
                                if (E.pos >= E.n_ctx) { st.finish = "length"; break; }
                                continue;
                            }

                            if (sm.temp() > 0.0f) {
                                for (int s = 0; s < K; ++s) uniforms[s] = sm.next_uniform();
                            }
                            D->draft(anchor, p0, K, sm.temp(), uniforms, draft_toks, sm.temp() > 0.0f ? &draws : nullptr);

                            verify_toks.resize(K + 1);
                            verify_toks[0] = anchor;
                            for (int s = 0; s < K; ++s) verify_toks[s + 1] = draft_toks[s];

                            const float * all_lg = E.forward(verify_toks.data(), K + 1, true);
                            int32_t bonus = -1;
                            const int n_acc = sm.verify_draft(all_lg, M.hp.n_vocab, K, draft_toks.data(),
                                                              sm.temp() > 0.0f ? draws.data() : nullptr, bonus);
                            st.draft_proposed += K;
                            st.draft_accepted += n_acc;
                            ++st.spec_steps;

                            int stop_at = -1;
                            for (int s = 0; s < n_acc; ++s) {
                                const int32_t dt = draft_toks[s];
                                if (dt == tok.eos || dt == end_sampling) { stop_at = s; break; }
                                ++n;
                                if (!on_token(dt)) { stop_at = s; break; }
                                if (n >= g.max_tokens) { st.finish = "length"; stop_at = s; break; }
                            }

                            const int n_commit = (stop_at >= 0) ? (stop_at + 1) : (n_acc + 1);
                            E.pos = p0 + n_commit;
                            for (int j = 0; j < n_commit; ++j) {
                                set_cell(p0 + j, verify_toks[j]);
                                toks.push_back(verify_toks[j]);
                            }
                            for (int j = n_commit; j <= K; ++j) set_cell(p0 + j, -1);
                            D->inject(E.taps_addr(), E.tap_stride(), p0, n_commit);
                            lg = all_lg + (size_t) (n_commit - 1) * M.hp.n_vocab;

                            if (stop_at >= 0) break;
                            if (bonus == tok.eos || bonus == end_sampling) break;
                            ++n;
                            if (!on_token(bonus)) break;
                            if (n >= g.max_tokens) { st.finish = "length"; break; }
                            if (E.pos >= E.n_ctx) { st.finish = "length"; break; }
                            anchor = bonus;
                        }
                        last_logits.assign(lg, lg + M.hp.n_vocab);
                    }
                }
            }
        }

        st.completion_tokens = n;
        st.t_prompt = t1 - t0;
        st.t_gen = now_s() - t1;
        if (D && st.spec_steps > 0) {
            fprintf(stderr,
                    "[request] prompt %d tok (%d cached), %.1f tok/s | gen %d tok, %.2f tok/s (spec %.2f tok/step, %.1f%% acc) | %s\n",
                    st.prompt_tokens, st.cached_tokens, (st.prompt_tokens - st.cached_tokens) / std::max(1e-9, st.t_prompt), n,
                    n / std::max(1e-9, st.t_gen), (double) (st.draft_accepted + st.spec_steps) / st.spec_steps,
                    100.0 * st.draft_accepted / std::max(1, st.draft_proposed), st.finish.c_str());
        } else {
            fprintf(stderr, "[request] prompt %d tok (%d cached), %.1f tok/s | gen %d tok, %.2f tok/s | %s\n", st.prompt_tokens,
                    st.cached_tokens, (st.prompt_tokens - st.cached_tokens) / std::max(1e-9, st.t_prompt), n,
                    n / std::max(1e-9, st.t_gen), st.finish.c_str());
        }
        return st;
    }

private:
    model & M;
    engine & E;
    dspark * D;
    int draft_n;
    tokenizer & tok;
    int32_t end_sampling;
    std::vector<int32_t> toks, cell_toks;
    std::vector<float> last_logits;
    int dec_start = -1;   // positions >= dec_start were run with full conv history kept
    struct checkpoint {
        std::vector<int32_t> toks;   // empty: unused slot
        std::vector<float> logits;   // after the last token
        uint64_t used = 0;
    };
    std::vector<checkpoint> ckpts;   // slot i <-> engine (+ dspark) state slot i
    uint64_t clock = 0;

    void set_cell(int p, int32_t t) {
        if ((int) cell_toks.size() <= p) cell_toks.resize(p + 1, -1);
        cell_toks[p] = t;
    }
    static size_t lcp(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return n;
    }

    const float * eval_prompt(const std::vector<int32_t> & req, int & cached) {
        const size_t L = lcp(toks, req);
        if (L == req.size() && L == toks.size() && !last_logits.empty()) {
            cached = (int) L;
            return last_logits.data();
        }
        const size_t want = std::min(L, req.size() - 1);   // the last prompt token is always evaluated for its logits
        size_t start = 0;
        const int max_rb = D ? std::min(engine::RING - 3, dspark::FRNN_RING - 1) : (engine::RING - 3);
        if (L == toks.size() && want == L) {
            start = L;
        } else if (dec_start >= 0 && (int) want >= dec_start && E.pos - (int) want <= max_rb) {
            start = want;
        } else {
            // deepest checkpoint that is a prefix of the request with its full-attention cells intact
            const size_t limit = lcp(cell_toks, req);
            int best = -1;
            for (int i = 0; i < (int) ckpts.size(); ++i) {
                const auto & c = ckpts[i];
                if (c.toks.empty() || c.toks.size() > limit) continue;   // also guarantees c.toks == req[0, size)
                if (best < 0 || c.toks.size() > ckpts[best].toks.size()) best = i;
            }
            if (best >= 0) {
                checkpoint & c = ckpts[best];
                c.used = ++clock;
                E.load_state(best);
                if (D) D->load_state(best);
                E.pos = (int) c.toks.size();
                toks = c.toks;
                dec_start = -1;
                if (c.toks.size() == req.size()) {
                    cached = (int) req.size();
                    last_logits = c.logits;
                    return last_logits.data();
                }
                start = c.toks.size();
            }
        }
        E.pos = (int) start;
        toks.resize(start);
        cached = (int) start;
        for (size_t p = start; p < req.size(); ++p) set_cell((int) p, req[p]);
        const float * lg = E.prefill({req.begin() + start, req.end()}, [&](int p0, int cn) {
            if (D) D->inject(E.taps_addr(), E.tap_stride(), p0, cn);
        });
        toks = req;
        dec_start = (int) req.size();
        if (!ckpts.empty()) {   // checkpoint the end of this prompt (in a free or the least recently used slot)
            int slot = 0;
            for (int i = 0; i < (int) ckpts.size(); ++i) {
                if (ckpts[i].toks == req) { slot = i; break; }
                if (ckpts[i].toks.empty() || (!ckpts[slot].toks.empty() && ckpts[i].used < ckpts[slot].used)) slot = i;
            }
            E.save_state(slot);
            if (D) D->save_state(slot);
            ckpts[slot] = {req, std::vector<float>(lg, lg + M.hp.n_vocab), ++clock};
        }
        return lg;
    }
};

// Holds back content that could be the start of a stop sequence; reports a match.
class stop_filter {
public:
    explicit stop_filter(const std::vector<std::string> & s) : stops(s) {
        for (auto & x : stops) hold = std::max(hold, x.size() - 1);
    }
    // returns releasable text; sets hit when a stop sequence completed (text before it is released)
    std::string push(const std::string & text, bool & hit) {
        buf += text;
        for (auto & s : stops) {
            const size_t p = buf.find(s);
            if (p != std::string::npos) {
                hit = true;
                std::string out = buf.substr(0, p);
                buf.clear();
                return out;
            }
        }
        if (buf.size() <= hold) return "";
        size_t cut = buf.size() - hold;
        while (cut > 0 && ((unsigned char) buf[cut] & 0xC0) == 0x80) --cut;   // keep UTF-8 characters whole
        std::string out = buf.substr(0, cut);
        buf.erase(0, cut);
        return out;
    }
    std::string flush() { std::string out; out.swap(buf); return out; }

private:
    std::vector<std::string> stops;
    size_t hold = 0;
    std::string buf;
};

struct bad_request : std::runtime_error {
    using std::runtime_error::runtime_error;
};

ojson error_body(const std::string & msg, const char * type) {
    return {{"error", {{"message", msg}, {"type", type}, {"param", nullptr}, {"code", nullptr}}}};
}

template <class T> T opt_get(const ojson & b, const char * key, T def) {
    const auto it = b.find(key);
    if (it == b.end() || it->is_null()) return def;
    try {
        return it->get<T>();
    } catch (const std::exception &) {
        throw bad_request(std::string("invalid type for '") + key + "'");
    }
}

gen_params parse_gen(const ojson & b, const server_options & o, int prompt_len, int n_ctx) {
    if (opt_get<int>(b, "n", 1) != 1) throw bad_request("only n = 1 is supported");
    gen_params g;
    const int room = n_ctx - prompt_len;
    int mt = o.max_tokens > 0 ? o.max_tokens : room;
    mt = opt_get<int>(b, "max_tokens", mt);
    mt = opt_get<int>(b, "max_completion_tokens", mt);
    if (mt < 1) throw bad_request("max_tokens must be >= 1");
    g.max_tokens = std::min(mt, room);
    g.sp = o.sp;
    g.sp.temp = opt_get<float>(b, "temperature", g.sp.temp);
    g.sp.top_p = opt_get<float>(b, "top_p", g.sp.top_p);
    g.sp.top_k = opt_get<int>(b, "top_k", g.sp.top_k);
    g.sp.min_p = opt_get<float>(b, "min_p", g.sp.min_p);
    g.sp.seed = b.contains("seed") && !b["seed"].is_null() ? opt_get<uint64_t>(b, "seed", 0) : std::random_device{}();
    if (b.contains("stop") && !b["stop"].is_null()) {
        const auto & s = b["stop"];
        if (s.is_string()) g.stop.push_back(s.get<std::string>());
        else if (s.is_array())
            for (auto & x : s) {
                if (!x.is_string()) throw bad_request("stop entries must be strings");
                if (!x.get<std::string>().empty()) g.stop.push_back(x.get<std::string>());
            }
        else throw bad_request("stop must be a string or an array of strings");
    }
    return g;
}

ojson usage_json(const gen_stats & st) {
    return {{"prompt_tokens", st.prompt_tokens},
            {"completion_tokens", st.completion_tokens},
            {"total_tokens", st.prompt_tokens + st.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}}};
}

std::string sse(const ojson & j) { return "data: " + dump(j) + "\n\n"; }

}  // namespace

int run_server(model & M, engine & E, tokenizer & tok, const server_options & opt, dspark * D) {
    auto S = std::make_shared<session>(M, E, D, opt.draft_n, tok, opt.cache_slots);
    const size_t ckpt_bytes = E.state_bytes() + (D ? D->state_bytes() : 0);
    fprintf(stderr, "prompt cache: %d checkpoint slot(s) x %.0f MiB (allocated on first use)\n", opt.cache_slots,
            ckpt_bytes / 1048576.0);
    httplib::Server svr;

    svr.set_default_headers({{"Access-Control-Allow-Origin", "*"},
                             {"Access-Control-Allow-Headers", "Content-Type, Authorization"},
                             {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"}});
    svr.Options(".*", [](const httplib::Request &, httplib::Response & res) { res.status = 204; });
    svr.set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        std::string msg = "internal error";
        int status = 500;
        const char * type = "server_error";
        try {
            std::rethrow_exception(ep);
        } catch (const bad_request & e) {
            msg = e.what(), status = 400, type = "invalid_request_error";
        } catch (const std::invalid_argument & e) {   // chat template rejections
            msg = e.what(), status = 400, type = "invalid_request_error";
        } catch (const nlohmann::json::exception & e) {
            msg = std::string("invalid JSON: ") + e.what(), status = 400, type = "invalid_request_error";
        } catch (const std::exception & e) {
            msg = e.what();
        }
        res.status = status;
        res.set_content(dump(error_body(msg, type)), "application/json");
    });

    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        const ojson j = {{"object", "list"},
                         {"data", ojson::array({{{"id", opt.model_id}, {"object", "model"}, {"created", 0}, {"owned_by", "local"}}})}};
        res.set_content(dump(j), "application/json");
    });

    // chat request -> prompt text (the GGUF chat template)
    auto chat_prompt = [&](const ojson & b) {
        double effort = opt.effort;
        if (b.contains("reasoning_effort")) effort = parse_effort(b["reasoning_effort"]);
        else if (b.contains("reasoning") && b["reasoning"].is_object() && b["reasoning"].contains("effort"))
            effort = parse_effort(b["reasoning"]["effort"]);
        return render_chat(b.value("messages", ojson()), b.value("tools", ojson()), effort);
    };
    // llama.cpp's helper endpoint: the rendered prompt of a chat request
    svr.Post("/apply-template", [&](const httplib::Request & req, httplib::Response & res) {
        res.set_content(dump({{"prompt", chat_prompt(ojson::parse(req.body))}}), "application/json");
    });

    // ---- /v1/chat/completions ---------------------------------------------------------------
    svr.Post("/v1/chat/completions", [&, S](const httplib::Request & req, httplib::Response & res) {
        const ojson b = ojson::parse(req.body);
        const std::string prompt = chat_prompt(b);
        auto ids = std::make_shared<std::vector<int32_t>>(tok.encode(prompt, true));
        if ((int) ids->size() >= E.n_ctx) throw bad_request("prompt is " + std::to_string(ids->size()) + " tokens; context is " + std::to_string(E.n_ctx));
        const gen_params g = parse_gen(b, opt, (int) ids->size(), E.n_ctx);
        const bool stream = opt_get<bool>(b, "stream", false);
        const bool usage_chunk = stream && b.contains("stream_options") && opt_get<bool>(b["stream_options"], "include_usage", false);
        const std::string id = random_id("chatcmpl-");
        const long created = (long) time(nullptr);

        // runs the request; emit(delta json) streams a chunk (returns false if the client went away)
        auto run = [&tok, S, ids, g, id, created, model_id = opt.model_id](const std::function<bool(const ojson &)> & emit,
                                                                           std::string & content, std::string & reasoning,
                                                                           ojson & calls) {
            std::lock_guard<std::mutex> lk(S->mu);
            output_parser parser(tok);
            stop_filter stops(g.stop);
            bool stop_hit = false, alive = true;
            auto handle = [&](const output_parser::delta & d, bool final) {
                ojson delta = ojson::object();
                if (!d.reasoning.empty()) { reasoning += d.reasoning; delta["reasoning_content"] = d.reasoning; }
                std::string text = stop_hit ? "" : stops.push(d.content, stop_hit);
                if (final && !stop_hit) text += stops.flush();
                if (!text.empty()) { content += text; delta["content"] = text; }
                for (const auto & c : d.calls) {
                    ojson tc = {{"index", calls.size()}, {"id", random_id("call_")}, {"type", "function"},
                                {"function", {{"name", c.name}, {"arguments", c.arguments}}}};
                    calls.push_back(tc);
                    delta["tool_calls"].push_back(tc);
                }
                if (!delta.empty()) alive = emit(delta) && alive;
            };
            gen_stats st = S->generate(*ids, g, [&](int32_t t) {
                handle(parser.push(t), false);
                return alive && !stop_hit;
            });
            handle(parser.flush(), true);
            if (!calls.empty()) st.finish = "tool_calls";
            return st;
        };

        if (!stream) {
            std::string content, reasoning;
            ojson calls = ojson::array();
            const gen_stats st = run([](const ojson &) { return true; }, content, reasoning, calls);
            ojson msg = {{"role", "assistant"}, {"content", content}};
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            if (!calls.empty()) {
                msg["tool_calls"] = calls;
                for (auto & c : msg["tool_calls"]) c.erase("index");   // index belongs to stream deltas only
            }
            const ojson j = {{"id", id},
                             {"object", "chat.completion"},
                             {"created", created},
                             {"model", opt.model_id},
                             {"choices", ojson::array({{{"index", 0}, {"message", msg}, {"logprobs", nullptr}, {"finish_reason", st.finish}}})},
                             {"usage", usage_json(st)}};
            res.set_content(dump(j), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [run, id, created, usage_chunk, model_id = opt.model_id](size_t, httplib::DataSink & sink) {
            auto chunk = [&](const ojson & delta, const ojson & finish) {
                return ojson{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id},
                             {"choices", ojson::array({{{"index", 0}, {"delta", delta}, {"logprobs", nullptr}, {"finish_reason", finish}}})}};
            };
            auto write = [&](const std::string & s) { return sink.write(s.data(), s.size()); };
            std::string content, reasoning;
            ojson calls = ojson::array();
            bool alive = write(sse(chunk({{"role", "assistant"}, {"content", ""}}, nullptr)));
            const gen_stats st = run([&](const ojson & d) { return alive = alive && write(sse(chunk(d, nullptr))); }, content, reasoning, calls);
            if (alive) {
                write(sse(chunk(ojson::object(), st.finish)));
                if (usage_chunk)
                    write(sse({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id},
                               {"choices", ojson::array()}, {"usage", usage_json(st)}}));
                write("data: [DONE]\n\n");
            }
            sink.done();
            return true;
        });
    });

    // ---- /v1/completions (raw prompt; control tokens in the text are parsed) --------------------
    svr.Post("/v1/completions", [&, S](const httplib::Request & req, httplib::Response & res) {
        const ojson b = ojson::parse(req.body);
        const ojson & p = b.value("prompt", ojson());
        auto ids = std::make_shared<std::vector<int32_t>>();
        if (p.is_string()) *ids = tok.encode(p.get<std::string>(), true);
        else if (p.is_array() && p.size() == 1 && p[0].is_string()) *ids = tok.encode(p[0].get<std::string>(), true);
        else if (p.is_array() && !p.empty() && p[0].is_number_integer())
            for (auto & x : p) {
                const int32_t t = x.get<int32_t>();
                if (t < 0 || t >= M.hp.n_vocab) throw bad_request("token id out of range");
                ids->push_back(t);
            }
        else throw bad_request("prompt must be a string, a one-element array of strings, or an array of token ids");
        if (ids->empty()) throw bad_request("empty prompt");
        if ((int) ids->size() >= E.n_ctx) throw bad_request("prompt longer than the context");
        const gen_params g = parse_gen(b, opt, (int) ids->size(), E.n_ctx);
        const bool stream = opt_get<bool>(b, "stream", false);
        const std::string id = random_id("cmpl-");
        const long created = (long) time(nullptr);

        auto run = [&tok, S, ids, g](const std::function<bool(const std::string &)> & emit, std::string & text) {
            std::lock_guard<std::mutex> lk(S->mu);
            stop_filter stops(g.stop);
            std::string pending;
            bool stop_hit = false, alive = true;
            gen_stats st = S->generate(*ids, g, [&](int32_t t) {
                pending += tok.decode(t);
                const std::string out = stops.push(take_utf8(pending), stop_hit);
                if (!out.empty()) { text += out; alive = emit(out) && alive; }
                return alive && !stop_hit;
            });
            if (!stop_hit) {
                const std::string out = stops.push(pending, stop_hit) + (stop_hit ? "" : stops.flush());
                if (!out.empty()) { text += out; emit(out); }
            }
            return st;
        };
        auto body = [id, created, model_id = opt.model_id](const ojson & choice) {
            return ojson{{"id", id}, {"object", "text_completion"}, {"created", created}, {"model", model_id}, {"choices", ojson::array({choice})}};
        };
        if (!stream) {
            std::string text;
            const gen_stats st = run([](const std::string &) { return true; }, text);
            ojson j = body({{"index", 0}, {"text", text}, {"logprobs", nullptr}, {"finish_reason", st.finish}});
            j["usage"] = usage_json(st);
            res.set_content(dump(j), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [run, body](size_t, httplib::DataSink & sink) {
            auto write = [&](const std::string & s) { return sink.write(s.data(), s.size()); };
            std::string text;
            bool alive = true;
            const gen_stats st = run([&](const std::string & t) {
                return alive = alive && write(sse(body({{"index", 0}, {"text", t}, {"logprobs", nullptr}, {"finish_reason", nullptr}})));
            }, text);
            if (alive) {
                write(sse(body({{"index", 0}, {"text", ""}, {"logprobs", nullptr}, {"finish_reason", st.finish}})));
                write("data: [DONE]\n\n");
            }
            sink.done();
            return true;
        });
    });

    if (!svr.bind_to_port(opt.host, opt.port)) die("cannot listen on %s:%d", opt.host.c_str(), opt.port);
    fprintf(stderr, "listening on http://%s:%d (model id '%s')\n", opt.host.c_str(), opt.port, opt.model_id.c_str());
    svr.listen_after_bind();
    return 0;
}
