#include "llmscope/core/intern.hpp"
#include "llmscope/session/session.hpp"
#include "llmscope/sink/stdout_sink.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

using namespace llmscope;

namespace {
void usage(const char* prog) {
    std::printf(
        "llmscope-cli  non-invasive tracer for llama.cpp (Phase 1)\n\n"
        "usage: %s --model <gguf> [options]\n\n"
        "  --model PATH      path to a .gguf model (required)\n"
        "  --prompt TEXT     prompt text (default: a short demo prompt)\n"
        "  -n, --predict N   tokens to generate (default 64)\n"
        "  --ctx N           context size (default 4096)\n"
        "  --threads N       cpu threads (default: hardware concurrency)\n"
        "  --ngl N           gpu layers to offload (default 0)\n"
        "  --cap N           max elements stat-sampled per tensor (default 1048576)\n"
        "  --no-stats        disable activation statistics (timing only)\n"
        "  --verbose         print a few raw node events for the first pass\n"
        "  -h, --help        show this help\n",
        prog);
}
}  // namespace

int main(int argc, char** argv) {
    Session::Config cfg;
    std::string prompt = "Explain what a transformer attention head does, in one sentence.";
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if      (a == "--model")                 cfg.model_path = need("--model");
        else if (a == "--prompt")                prompt = need("--prompt");
        else if (a == "-n" || a == "--predict")  cfg.n_predict = std::atoi(need("--predict").c_str());
        else if (a == "--ctx")                   cfg.n_ctx = std::atoi(need("--ctx").c_str());
        else if (a == "--threads")               cfg.n_threads = std::atoi(need("--threads").c_str());
        else if (a == "--ngl")                   cfg.n_gpu_layers = std::atoi(need("--ngl").c_str());
        else if (a == "--cap")                   cfg.max_capture_elems = std::atoll(need("--cap").c_str());
        else if (a == "--no-stats")              cfg.capture_stats = false;
        else if (a == "--verbose")               verbose = true;
        else if (a == "-h" || a == "--help")     { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "error: --model is required\n\n");
        usage(argv[0]);
        return 2;
    }

    try {
        StringInternTable names;
        StdoutSink sink(names, verbose);
        std::printf("llmscope  model=%s  predict=%d  ctx=%d  ngl=%d  stats=%s\n\n",
                    cfg.model_path.c_str(), cfg.n_predict, cfg.n_ctx, cfg.n_gpu_layers,
                    cfg.capture_stats ? "on" : "off");
        Session session(cfg, sink, names);
        session.generate(prompt);
        std::printf("\ninterned node names: %zu\n", names.size());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
    return 0;
}
