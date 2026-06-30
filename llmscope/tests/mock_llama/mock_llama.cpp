// A minimal but behaviorally faithful mock of the subset of the ggml / llama.cpp
// C API that LlamaCppAdapter and Session use. It exists so the real adapter and
// session code paths can be executed and asserted WITHOUT a GGUF model or a
// llama.cpp build: llama_decode() here builds a synthetic transformer graph and
// drives the registered cb_eval callback (ask=true then ask=false) for every
// node, with real F32 data so the activation-stat kernel runs. Two anomalies are
// injected (a NaN and an exploded tensor) to prove the adapter's detection path.
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {
int g_host_sentinel = 1;
const ggml_backend_buffer_t HOST_BUF = reinterpret_cast<ggml_backend_buffer_t>(&g_host_sentinel);

struct mock_context {
    ggml_backend_sched_eval_callback cb{nullptr};
    void*         ud{nullptr};
    int           n_layers{4};
    std::uint64_t decode_count{0};
};
struct mock_model { int dummy; };
struct mock_vocab { int dummy; };
mock_vocab   g_vocab{0};
int          g_sampler_sentinel = 1;
}  // namespace

extern "C" {

// ---- ggml helpers ----
std::int64_t ggml_nelements(const ggml_tensor* t) {
    std::int64_t n = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) n *= (t->ne[i] > 0 ? t->ne[i] : 1);
    return n;
}
std::size_t ggml_nbytes(const ggml_tensor* t) { return static_cast<std::size_t>(ggml_nelements(t)) * 4; }
bool        ggml_is_contiguous(const ggml_tensor*) { return true; }
const char* ggml_op_name(ggml_op op) { return op == GGML_OP_MUL_MAT ? "MUL_MAT" : "NONE"; }
const char* ggml_type_name(ggml_type t) { return t == GGML_TYPE_F32 ? "f32" : "other"; }
bool        ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b == HOST_BUF; }
void        ggml_backend_tensor_get(const ggml_tensor* t, void* data, std::size_t off, std::size_t size) {
    std::memcpy(data, static_cast<const char*>(t->data) + off, size);
}

// ---- llama lifecycle ----
void llama_backend_init(void) {}
void llama_backend_free(void) {}
llama_model_params   llama_model_default_params(void) { llama_model_params p; p.n_gpu_layers = 0; return p; }
llama_context_params llama_context_default_params(void) {
    llama_context_params p{}; p.n_ctx = 4096; p.n_batch = 2048; p.n_threads = 1;
    p.n_threads_batch = 1; p.cb_eval = nullptr; p.cb_eval_user_data = nullptr; return p;
}
llama_sampler_chain_params llama_sampler_chain_default_params(void) { return {0}; }

llama_model* llama_model_load_from_file(const char*, llama_model_params) {
    return reinterpret_cast<llama_model*>(new mock_model{0});
}
const llama_vocab* llama_model_get_vocab(const llama_model*) {
    return reinterpret_cast<const llama_vocab*>(&g_vocab);
}
llama_context* llama_init_from_model(llama_model*, llama_context_params p) {
    auto* c = new mock_context();
    c->cb = p.cb_eval; c->ud = p.cb_eval_user_data;
    return reinterpret_cast<llama_context*>(c);
}
void llama_free(llama_context* c)     { delete reinterpret_cast<mock_context*>(c); }
void llama_model_free(llama_model* m) { delete reinterpret_cast<mock_model*>(m); }

llama_sampler* llama_sampler_chain_init(llama_sampler_chain_params) {
    return reinterpret_cast<llama_sampler*>(&g_sampler_sentinel);
}
void        llama_sampler_chain_add(llama_sampler*, llama_sampler*) {}
llama_sampler* llama_sampler_init_greedy(void) { return reinterpret_cast<llama_sampler*>(&g_sampler_sentinel); }
void        llama_sampler_free(llama_sampler*) {}
llama_token llama_sampler_sample(llama_sampler*, llama_context*, std::int32_t) { return 100; }
bool        llama_vocab_is_eog(const llama_vocab*, llama_token) { return false; }

std::int32_t llama_tokenize(const llama_vocab*, const char*, std::int32_t,
                            llama_token* tokens, std::int32_t n_max, bool, bool) {
    constexpr std::int32_t n = 4;                 // pretend the prompt is 4 tokens
    if (!tokens || n_max <= 0) return -n;          // Session asks for the size first
    const std::int32_t c = n < n_max ? n : n_max;
    for (std::int32_t i = 0; i < c; ++i) tokens[i] = 1000 + i;
    return c;
}
std::int32_t llama_token_to_piece(const llama_vocab*, llama_token t, char* buf,
                                  std::int32_t length, std::int32_t, bool) {
    char tmp[32];
    const int n = std::snprintf(tmp, sizeof(tmp), " t%d", static_cast<int>(t));
    if (n > length) return -n;
    std::memcpy(buf, tmp, static_cast<std::size_t>(n));
    return n;
}
llama_batch llama_batch_get_one(llama_token* tokens, std::int32_t n_tokens) {
    llama_batch b; b.n_tokens = n_tokens; b.token = tokens; return b;
}

// ---- the heart: build a transformer graph and drive the eval callback ----
std::int32_t llama_decode(llama_context* cc, llama_batch) {
    auto* c = reinterpret_cast<mock_context*>(cc);
    if (!c->cb) return 0;
    const std::uint64_t d = c->decode_count++;
    std::mt19937 rng(static_cast<unsigned>(1234 + d));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto node = [&](const std::string& name, ggml_op op, std::int64_t n0,
                    const std::function<void(float*, std::int64_t)>& fill) {
        ggml_tensor t;
        std::memset(&t, 0, sizeof(t));
        t.type = GGML_TYPE_F32; t.op = op;
        t.ne[0] = n0; t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
        t.nb[0] = 4; t.nb[1] = t.nb[2] = t.nb[3] = 4 * static_cast<std::size_t>(n0);
        t.buffer = HOST_BUF;
        std::strncpy(t.name, name.c_str(), GGML_MAX_NAME - 1);

        c->cb(&t, true, c->ud);                    // pre-compute: tensor not yet materialized
        std::vector<float> data(static_cast<std::size_t>(n0));
        t.data = data.data();
        fill(data.data(), n0);                     // "compute"
        c->cb(&t, false, c->ud);                   // post-compute: adapter samples stats here
    };
    auto fnorm = [&](float* p, std::int64_t n) { for (std::int64_t i = 0; i < n; ++i) p[i] = nd(rng); };

    node("inp_embd", GGML_OP_NONE, 256, fnorm);
    for (int l = 0; l < c->n_layers; ++l) {
        auto L = [&](const char* base) { return std::string(base) + "-" + std::to_string(l); };
        node(L("attn_norm"),   GGML_OP_NONE,    256, fnorm);
        node(L("Qcur"),        GGML_OP_MUL_MAT, 256, fnorm);
        node(L("Kcur"),        GGML_OP_MUL_MAT, 256, fnorm);
        node(L("Vcur"),        GGML_OP_MUL_MAT, 256, fnorm);
        node(L("kq_soft_max"), GGML_OP_NONE,    256,
             [&](float* p, std::int64_t n) { fnorm(p, n); if (l == 1 && d == 1) p[0] = std::nanf(""); });
        node(L("kqv_out"),     GGML_OP_MUL_MAT, 256, fnorm);
        node(L("ffn_norm"),    GGML_OP_NONE,    256, fnorm);
        node(L("ffn_gate"),    GGML_OP_MUL_MAT, 256, fnorm);
        node(L("ffn_up"),      GGML_OP_MUL_MAT, 256, fnorm);
        node(L("ffn_down"),    GGML_OP_MUL_MAT, 256,
             [&](float* p, std::int64_t n) { fnorm(p, n); if (l == 2 && d == 2) for (std::int64_t i = 0; i < n; ++i) p[i] = 1.0e6f; });
    }
    node("result_norm",   GGML_OP_NONE,    256,  fnorm);
    node("result_output", GGML_OP_MUL_MAT, 4096, fnorm);
    return 0;
}

}  // extern "C"
