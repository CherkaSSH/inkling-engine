// OpenAI-compatible HTTP server (/v1/chat/completions, /v1/completions, /v1/models) with prompt caching.
#pragma once
#include "sampler.h"

#include <string>

class model;
class engine;
class dspark;
class tokenizer;

struct server_options {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id;
    double effort = 0.9;    // default thinking effort when a request has no reasoning_effort
    sampler_params sp;      // defaults for unset sampling fields
    int max_tokens = 0;     // default completion budget (0: rest of the context)
    int cache_slots = 1;    // prompt-cache checkpoints (each holds conv rings + sliding-window KV)
    int draft_n = 3;        // DSpark draft tokens per step (1..7)
    int idle_unload_s = -1; // seconds idle before unloading MoE experts (-1: 300s when streaming, 0: off)
    bool warmup = true;     // warm up Vulkan pipelines before serving requests
};

int run_server(model & m, engine & e, tokenizer & tok, const server_options & opt, dspark * draft = nullptr);
