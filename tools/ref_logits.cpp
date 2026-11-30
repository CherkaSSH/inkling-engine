// Reference: last-token logits from upstream llama.cpp for a token-id list (verification only).
// build: g++ -O2 -std=c++17 ref_logits.cpp -I$LLAMA/include -I$LLAMA/ggml/include -L$LLAMA/build/bin -lllama -lggml -lggml-base
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: ref_logits model.gguf ngl out.f32 [n_ubatch] < ids\n"); return 1; }
    std::vector<llama_token> ids;
    int x;
    while (scanf("%d", &x) == 1) ids.push_back(x);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = atoi(argv[2]);
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = ids.size() + 64 > 4096 ? (uint32_t) ids.size() + 64 : 4096;
    cp.n_batch = ids.size() > 512 ? (uint32_t) ids.size() : 512;
    if (argc > 4) cp.n_ubatch = atoi(argv[4]);
    llama_context * ctx = llama_init_from_model(m, cp);
    llama_batch b = llama_batch_get_one(ids.data(), (int) ids.size());
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    const float * lg = llama_get_logits_ith(ctx, -1);
    FILE * f = fopen(argv[3], "wb");
    fwrite(lg, 4, nv, f);
    fclose(f);
    fprintf(stderr, "wrote %d logits for %zu tokens\n", nv, ids.size());
    return 0;
}
