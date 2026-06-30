#pragma once
#include "../adapters/adapter.hpp"
#include "../core/intern.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace llmscope {

// Owns a llama.cpp model + context, registers the adapter via cb_eval, and runs a
// prompt while bracketing every llama_decode as a token span (Tier-1). Heavy
// llama/ggml types live behind a pImpl, so this header carries no llama dependency.
class Session {
public:
    struct Config {
        std::string   model_path;
        int           n_ctx        = 4096;
        int           n_batch      = 2048;
        int           n_threads    = 0;     // 0 -> hardware_concurrency
        int           n_gpu_layers = 0;
        int           n_predict    = 64;
        bool          capture_stats = true;
        std::int64_t  max_capture_elems = 1 << 20;
        std::uint32_t session_id   = 0;
    };

    Session(const Config& cfg, Sink& sink, StringInternTable& names);
    ~Session();

    Session(const Session&)            = delete;
    Session& operator=(const Session&) = delete;

    // Tokenize `prompt`, run prefill + up to n_predict decode steps, streaming each
    // pass to the sink. Calls sink.finalize() at the end.
    void generate(const std::string& prompt);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace llmscope
