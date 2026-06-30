// Drives the REAL Session + LlamaCppAdapter against the mock llama.cpp backend and
// asserts the end-to-end hook path: cb_eval -> TraceEvent construction -> node-name
// grammar -> activation stats -> anomaly flags -> sink. No model, no llama build.
#include "llmscope/adapters/adapter.hpp"
#include "llmscope/core/intern.hpp"
#include "llmscope/session/session.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string_view>

using namespace llmscope;

namespace {
struct CountingSink : Sink {
    StringInternTable& names;
    std::uint64_t events{0}, tokens{0}, nan{0}, inf{0}, explode{0}, attn{0}, mlp{0}, norm{0};
    bool saw_kq_soft_max_1{false};
    explicit CountingSink(StringInternTable& n) : names(n) {}
    void consume(const TokenRecord&, std::span<const TraceEvent> evs) override {
        ++tokens;
        for (const auto& e : evs) {
            ++events;
            if (e.anomaly & Anomaly_HasNaN)    ++nan;
            if (e.anomaly & Anomaly_HasInf)    ++inf;
            if (e.anomaly & Anomaly_Explosion) ++explode;
            if (e.type == LayerType::Attention) ++attn;
            if (e.type == LayerType::MLP)        ++mlp;
            if (e.type == LayerType::Norm)       ++norm;
            if (names.resolve(e.layer_id) == std::string_view("kq_soft_max-1")) saw_kq_soft_max_1 = true;
        }
    }
};
}  // namespace

int main() {
    StringInternTable names;
    CountingSink sink(names);
    Session::Config cfg;
    cfg.model_path = "mock"; cfg.n_predict = 3; cfg.capture_stats = true;
    Session s(cfg, sink, names);
    s.generate("hello world");

    std::printf("decodes (token spans) : %llu\n", static_cast<unsigned long long>(sink.tokens));
    std::printf("node events           : %llu (attn=%llu mlp=%llu norm=%llu)\n",
                static_cast<unsigned long long>(sink.events), static_cast<unsigned long long>(sink.attn),
                static_cast<unsigned long long>(sink.mlp), static_cast<unsigned long long>(sink.norm));
    std::printf("anomalies detected    : nan=%llu inf=%llu explode=%llu\n",
                static_cast<unsigned long long>(sink.nan), static_cast<unsigned long long>(sink.inf),
                static_cast<unsigned long long>(sink.explode));

    // prefill + 3 decodes = 4 token spans; each graph has 1 + 4*10 + 2 = 43 nodes.
    assert(sink.tokens == 4);
    assert(sink.events == 4 * 43);
    assert(sink.saw_kq_soft_max_1);        // node-name grammar resolved an attention node
    assert(sink.attn > 0 && sink.mlp > 0 && sink.norm > 0);
    assert(sink.nan >= 1);                 // injected NaN flagged by the real stat path
    assert(sink.explode >= 1);             // injected exploded tensor flagged
    std::printf("\nMOCK-LLAMA INTEGRATION PASSED: real adapter + session executed end-to-end\n");
    return 0;
}
