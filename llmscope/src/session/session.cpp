#include "llmscope/session/session.hpp"

#include "llmscope/adapters/llama_adapter.hpp"
#include "llmscope/core/clock.hpp"
#include "llmscope/core/trace_context.hpp"

#include "llama.h"

#include <algorithm>
#include <stdexcept>
#include <thread>
#include <vector>

namespace llmscope {

struct Session::Impl {
    Config             cfg;
    Sink&              sink;
    StringInternTable& names;

    llama_model*       model = nullptr;
    llama_context*     ctx   = nullptr;
    const llama_vocab* vocab = nullptr;
    llama_sampler*     smpl  = nullptr;
    std::unique_ptr<LlamaCppAdapter> adapter;
    TraceContextManager tctx;

    Impl(const Config& c, Sink& s, StringInternTable& n) : cfg(c), sink(s), names(n) {}
};

Session::Session(const Config& cfg, Sink& sink, StringInternTable& names)
    : impl_(std::make_unique<Impl>(cfg, sink, names)) {
    llama_backend_init();

    LlamaCppAdapter::Options aopt;
    aopt.capture_stats     = cfg.capture_stats;
    aopt.max_capture_elems = cfg.max_capture_elems;
    aopt.default_device    = cfg.n_gpu_layers > 0 ? DeviceType::CUDA : DeviceType::CPU;
    impl_->adapter = std::make_unique<LlamaCppAdapter>(cfg.session_id, names, aopt);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.n_gpu_layers;
    impl_->model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!impl_->model) throw std::runtime_error("failed to load model: " + cfg.model_path);

    impl_->vocab = llama_model_get_vocab(impl_->model);

    const int threads = cfg.n_threads > 0
        ? cfg.n_threads
        : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = static_cast<std::uint32_t>(cfg.n_ctx);
    cparams.n_batch           = static_cast<std::uint32_t>(cfg.n_batch);
    cparams.n_threads         = threads;
    cparams.n_threads_batch   = threads;
    cparams.cb_eval           = &LlamaCppAdapter::eval_callback;  // <-- the non-invasive hook
    cparams.cb_eval_user_data = impl_->adapter.get();

    impl_->ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->ctx) throw std::runtime_error("failed to create llama_context");

    impl_->smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(impl_->smpl, llama_sampler_init_greedy());
}

Session::~Session() {
    if (impl_) {
        if (impl_->smpl)  llama_sampler_free(impl_->smpl);
        if (impl_->ctx)   llama_free(impl_->ctx);
        if (impl_->model) llama_model_free(impl_->model);
        llama_backend_free();
    }
}

namespace {

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text, bool add_special) {
    const int needed = -llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()),
                                       nullptr, 0, add_special, /*parse_special=*/true);
    std::vector<llama_token> out(needed > 0 ? static_cast<std::size_t>(needed) : 0);
    if (needed > 0)
        llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()),
                       out.data(), static_cast<int>(out.size()), add_special, true);
    return out;
}

std::string token_to_piece(const llama_vocab* vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), /*lstrip=*/0, /*special=*/true);
    if (n >= 0) return std::string(buf, buf + n);
    std::string big(static_cast<std::size_t>(-n), '\0');
    n = llama_token_to_piece(vocab, tok, big.data(), static_cast<int>(big.size()), 0, true);
    big.resize(n > 0 ? static_cast<std::size_t>(n) : 0);
    return big;
}

}  // namespace

void Session::generate(const std::string& prompt) {
    auto& I = *impl_;
    const SpanContext request = I.tctx.start_request();

    std::vector<llama_token> toks = tokenize(I.vocab, prompt, /*add_special=*/true);
    if (toks.empty()) throw std::runtime_error("prompt tokenized to zero tokens");

    std::uint32_t step = 0;

    // ---- prefill: one forward pass over the whole prompt -------------------
    {
        const SpanContext tc = I.tctx.start_child(request);
        I.adapter->begin_token(tc, step);
        llama_batch batch = llama_batch_get_one(toks.data(), static_cast<int>(toks.size()));
        const std::uint64_t s = now_ns();
        if (llama_decode(I.ctx, batch) != 0) throw std::runtime_error("llama_decode failed (prefill)");
        const std::uint64_t e = now_ns();

        TokenRecord r;
        r.index = step; r.ctx = tc; r.start_ns = s; r.end_ns = e;
        r.token = toks.back(); r.is_prefill = true;
        I.sink.consume(r, I.adapter->events());
        I.adapter->clear();
        ++step;
    }

    // ---- autoregressive decode: one forward pass per generated token -------
    for (int i = 0; i < I.cfg.n_predict; ++i) {
        llama_token tok = llama_sampler_sample(I.smpl, I.ctx, -1);
        if (llama_vocab_is_eog(I.vocab, tok)) break;

        const std::string piece = token_to_piece(I.vocab, tok);
        const SpanContext tc = I.tctx.start_child(request);
        I.adapter->begin_token(tc, step);

        llama_batch batch = llama_batch_get_one(&tok, 1);  // llama_batch_get_one wants non-const
        const std::uint64_t s = now_ns();
        if (llama_decode(I.ctx, batch) != 0) break;
        const std::uint64_t e = now_ns();

        TokenRecord r;
        r.index = step; r.ctx = tc; r.start_ns = s; r.end_ns = e;
        r.token = tok; r.piece = piece; r.is_prefill = false;
        I.sink.consume(r, I.adapter->events());
        I.adapter->clear();
        ++step;
    }

    I.sink.finalize();
}

}  // namespace llmscope
