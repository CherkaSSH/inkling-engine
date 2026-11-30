// Reference intermediates: run upstream llama.cpp on a token-id list and write every graph tensor whose name
// matches one of the given prefixes as raw f32 (verification only).
// build: g++ -O2 -std=c++17 ref_dump.cpp -I$LLAMA/include -I$LLAMA/ggml/include -L$LLAMA/build/bin -lllama -lggml -lggml-base
// usage: ref_dump model.gguf outdir n_ubatch prefix... < ids
//   writes outdir/<name>.f32 (ne0 fastest; a repeated name gets ~1, ~2, ...) and appends
//   "<name> ne0 ne1 ne2 ne3" to outdir/index.txt. Use one ubatch: a later ubatch reuses the names.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Dump {
    std::string dir;
    std::vector<std::string> prefixes;
    FILE * index = nullptr;
    std::map<std::string, int> seen;   // a name repeats within a layer (e.g. both HC mixers): name, name~1, ...
};

static bool wanted(const Dump & d, const char * name) {
    for (const auto & p : d.prefixes) {
        if (strncmp(name, p.c_str(), p.size()) == 0) return true;
    }
    return false;
}

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto & d = *(Dump *) ud;
    if (!wanted(d, t->name)) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32) {
        fprintf(stderr, "skip %s (type %s)\n", t->name, ggml_type_name(t->type));
        return true;
    }
    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> out;
    out.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    size_t o = i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                    out.push_back(*(const float *) (raw.data() + o));
                }
    const int k = d.seen[t->name]++;
    const std::string name = k == 0 ? std::string(t->name) : std::string(t->name) + "~" + std::to_string(k);
    std::string path = d.dir + "/" + name + ".f32";
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
    fprintf(d.index, "%s %lld %lld %lld %lld\n", name.c_str(), (long long) t->ne[0], (long long) t->ne[1],
            (long long) t->ne[2], (long long) t->ne[3]);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: ref_dump model.gguf outdir n_ubatch prefix... < ids\n"); return 1; }
    std::vector<llama_token> ids;
    int x;
    while (scanf("%d", &x) == 1) ids.push_back(x);
    Dump d;
    d.dir = argv[2];
    for (int i = 4; i < argc; ++i) d.prefixes.push_back(argv[i]);
    d.index = fopen((d.dir + "/index.txt").c_str(), "w");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = ids.size() + 64 > 4096 ? (uint32_t) ids.size() + 64 : 4096;
    cp.n_batch = ids.size() > 512 ? (uint32_t) ids.size() : 512;
    cp.n_ubatch = atoi(argv[3]);
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &d;
    llama_context * ctx = llama_init_from_model(m, cp);
    llama_batch b = llama_batch_get_one(ids.data(), (int) ids.size());
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    fclose(d.index);
    return 0;
}
