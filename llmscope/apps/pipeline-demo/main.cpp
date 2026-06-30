// End-to-end pipeline demo with NO llama dependency: a synthetic "inference" thread
// streams trace events through the SPSC queue into the background aggregator, which
// maintains rolling per-layer stats, flags latency spikes, and fills the history
// ring. We then snapshot history and export JSON + CSV. This is what the real
// llama-fed pipeline does, minus the model.
#include "llmscope/core/intern.hpp"
#include "llmscope/core/trace_context.hpp"
#include "llmscope/export/csv_export.hpp"
#include "llmscope/export/json_export.hpp"
#include "llmscope/pipeline/aggregator.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace llmscope;

namespace {
struct NodeSpec { const char* fmt; LayerType type; double base_ms; };
const NodeSpec kNodes[] = {
    {"attn_norm-%d",   LayerType::Norm,      0.05},
    {"Qcur-%d",        LayerType::Attention, 0.30},
    {"Kcur-%d",        LayerType::Attention, 0.30},
    {"Vcur-%d",        LayerType::Attention, 0.30},
    {"kq_soft_max-%d", LayerType::Attention, 0.45},
    {"kqv_out-%d",     LayerType::Attention, 0.40},
    {"ffn_norm-%d",    LayerType::Norm,      0.05},
    {"ffn_gate-%d",    LayerType::MLP,       0.60},
    {"ffn_up-%d",      LayerType::MLP,       0.60},
    {"ffn_down-%d",    LayerType::MLP,       0.65},
};
}  // namespace

int main(int argc, char** argv) {
    int tokens = 8, layers = 12;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) tokens = std::atoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s [--tokens N] [--layers L]\n", argv[0]); return 0;
        }
    }

    StringInternTable   names;
    TraceContextManager tctx;
    // The history ring (~13 MB) and queue (~3 MB) are large; heap-allocate them.
    // This is the canonical pattern: never place these on the stack.
    auto queue_ptr   = std::make_unique<EventQueue>();
    auto history_ptr = std::make_unique<EventHistory>();
    EventQueue&   queue   = *queue_ptr;
    EventHistory& history = *history_ptr;

    AggregatorParams params; params.warmup = 4; params.k_sigma = 5.0;
    Aggregator aggregator(queue, history, params);

    std::mt19937_64 rng(1234);
    std::normal_distribution<double> jitter(1.0, 0.06);
    std::uint64_t seq = 0, produced = 0;

    const SpanContext request = tctx.start_request();
    const auto t0 = std::chrono::steady_clock::now();

    auto push = [&](const std::string& name, LayerType type, int block,
                    std::uint32_t tok, const SpanContext& parent, double ms,
                    bool nan_stats) {
        TraceEvent e;
        e.seq = seq++; e.ctx = tctx.start_child(parent); e.token_index = tok;
        e.layer_id = names.intern(name); e.type = type; e.layer_index = block;
        e.device = DeviceType::CPU;
        const auto base = std::chrono::steady_clock::now() - t0;
        const std::uint64_t start = static_cast<std::uint64_t>(base.count());
        e.start_ns = start;
        e.end_ns   = start + static_cast<std::uint64_t>(ms * 1.0e6);
        e.out_shape.dims = {4096, 1, 1, 1}; e.out_shape.rank = 1; e.out_shape.dtype = DType::F32;
        e.stats = {0.02f, 0.45f, -3.0f, 3.0f, 0.08f, true};
        if (nan_stats) { e.stats.valid = true; e.anomaly |= Anomaly_HasNaN; }
        while (!queue.try_push(e)) std::this_thread::yield();  // demo: never drop
        ++produced;
    };

    // Synthetic generation. Inject one latency spike and one NaN partway through.
    for (int tok = 0; tok < tokens; ++tok) {
        const SpanContext tspan = tctx.start_child(request);
        push("inp_embd", LayerType::Embedding, -1, tok, tspan, 0.04 * jitter(rng), false);
        for (int l = 0; l < layers; ++l) {
            char buf[64];
            for (const auto& n : kNodes) {
                std::snprintf(buf, sizeof(buf), n.fmt, l);
                double ms = n.base_ms * jitter(rng);
                const bool spike = (tok == tokens - 2 && l == layers / 2 &&
                                    n.type == LayerType::MLP);
                if (spike) ms *= 40.0;                          // latency spike
                const bool nanflag = (tok == 1 && l == 3 && n.type == LayerType::Attention);
                push(buf, n.type, l, tok, tspan, ms, nanflag);  // NaN injection
            }
        }
        push("result_norm",   LayerType::Norm,       -1, tok, tspan, 0.05 * jitter(rng), false);
        push("result_output", LayerType::OutputHead, -1, tok, tspan, 0.35 * jitter(rng), false);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    aggregator.stop();
    const AggregatorSnapshot snap = aggregator.snapshot();

    std::printf("=============== pipeline demo ===============\n");
    std::printf("produced events   : %llu\n", (unsigned long long)produced);
    std::printf("processed         : %llu\n", (unsigned long long)snap.processed);
    std::printf("dropped (overflow): %llu\n", (unsigned long long)snap.dropped);
    std::printf("latency spikes    : %llu\n", (unsigned long long)snap.spikes);
    std::printf("nan / inf / explode: %llu / %llu / %llu\n",
                (unsigned long long)snap.nan_events, (unsigned long long)snap.inf_events,
                (unsigned long long)snap.exploded);
    std::printf("history written   : %llu (capacity %zu)\n",
                (unsigned long long)history.total_written(), EventHistory::capacity());
    std::printf("interned names    : %zu\n", names.size());

    std::vector<TraceEvent> hist;
    history.snapshot(hist, history.capacity());
    std::printf("history snapshot  : %zu events\n", hist.size());

    {
        std::ofstream js("llmscope-trace.json");  to_json(js, hist, names);
        std::ofstream cs("llmscope-trace.csv");   to_csv(cs, hist, names);
    }
    std::printf("wrote llmscope-trace.json and llmscope-trace.csv\n");
    std::printf("=============================================\n");
    return 0;
}
