#pragma once
#include "../adapters/adapter.hpp"
#include "../core/intern.hpp"
#include <algorithm>
#include <cstdio>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace llmscope {

// Prints a per-pass line live, accumulates per-type and per-block latency, and
// prints a summary table on finalize(). This is what proves the hook end to end:
// if real llama.cpp node names, shapes, dtypes, and activation stats show up here,
// the instrumentation works.
class StdoutSink : public Sink {
public:
    explicit StdoutSink(const StringInternTable& names, bool verbose = false,
                        int sample_events = 8)
        : names_(names), verbose_(verbose), sample_events_(sample_events) {}

    void consume(const TokenRecord& tok, std::span<const TraceEvent> events) override {
        ++tokens_;
        total_token_ms_ += tok.latency_ms();

        for (const auto& e : events) {
            ++nodes_;
            const float ms = e.latency_ms();
            auto& bt = by_type_[e.type];
            bt.count += 1; bt.ms += ms;
            if (e.layer_index >= 0) {
                auto& bl = by_block_[e.layer_index];
                bl.count += 1; bl.ms += ms;
            }
            if (e.anomaly != Anomaly_None)     ++anomalies_;
            if (e.anomaly & Anomaly_HasNaN)    ++nan_;
            if (e.anomaly & Anomaly_HasInf)    ++inf_;
            if (e.anomaly & Anomaly_Explosion) ++explode_;
        }

        std::printf("[pass %4u] %-7s %8.2f ms  %5zu nodes  %s\n",
                    tok.index, tok.is_prefill ? "prefill" : "decode",
                    tok.latency_ms(), events.size(), display_piece(tok).c_str());

        if (verbose_ && !printed_sample_ && !events.empty()) {
            printed_sample_ = true;
            std::printf("          --- first %d node events of this pass ---\n", sample_events_);
            int shown = 0;
            for (const auto& e : events) { if (shown++ >= sample_events_) break; print_event(e); }
        }
    }

    void finalize() override {
        std::printf("\n================ trace summary ================\n");
        std::printf("passes (decodes) : %llu\n", (unsigned long long)tokens_);
        std::printf("node events      : %llu\n", (unsigned long long)nodes_);
        if (total_token_ms_ > 0.0)
            std::printf("throughput       : %.2f passes/sec\n",
                        1000.0 * static_cast<double>(tokens_) / total_token_ms_);
        std::printf("anomalies        : %llu  (nan=%llu inf=%llu explode=%llu)\n",
                    (unsigned long long)anomalies_, (unsigned long long)nan_,
                    (unsigned long long)inf_, (unsigned long long)explode_);

        std::printf("\nlatency by layer type:\n");
        std::printf("  %-10s %10s %12s %12s\n", "type", "count", "total ms", "avg us");
        for (const auto& [t, a] : by_type_)
            std::printf("  %-10s %10llu %12.2f %12.2f\n",
                        std::string(to_string(t)).c_str(), (unsigned long long)a.count,
                        a.ms, a.count ? 1000.0 * a.ms / static_cast<double>(a.count) : 0.0);

        std::printf("\nslowest transformer blocks (top 8 by total ms):\n");
        std::vector<std::pair<int, Agg>> blocks(by_block_.begin(), by_block_.end());
        std::sort(blocks.begin(), blocks.end(),
                  [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        std::printf("  %-8s %10s %12s\n", "block", "count", "total ms");
        for (std::size_t i = 0; i < blocks.size() && i < 8; ++i)
            std::printf("  %-8d %10llu %12.2f\n", blocks[i].first,
                        (unsigned long long)blocks[i].second.count, blocks[i].second.ms);
        std::printf("===============================================\n");
    }

private:
    struct Agg { std::uint64_t count{0}; double ms{0}; };

    [[nodiscard]] std::string display_piece(const TokenRecord& tok) const {
        if (tok.is_prefill) return "[prompt]";
        std::string out;
        for (const char c : tok.piece) {
            if (c == '\n') out += "\\n";
            else if (c == '\t') out += "\\t";
            else out += c;
        }
        return "\"" + out + "\"";
    }

    void print_event(const TraceEvent& e) const {
        const std::string_view nm = names_.resolve(e.layer_id);
        const auto& s = e.out_shape;
        std::printf("          %-18.*s blk=%-3d %-9s %6.3f ms  [%lld,%lld,%lld,%lld] %-4s",
                    (int)nm.size(), nm.data(), e.layer_index,
                    std::string(to_string(e.type)).c_str(), e.latency_ms(),
                    (long long)s.dims[0], (long long)s.dims[1],
                    (long long)s.dims[2], (long long)s.dims[3],
                    std::string(to_string(s.dtype)).c_str());
        if (e.stats.valid)
            std::printf("  mean=%+.3e sd=%.3e spars=%.1f%%",
                        e.stats.mean, e.stats.stddev, 100.0f * e.stats.sparsity);
        std::printf("\n");
    }

    const StringInternTable& names_;
    bool verbose_;
    int  sample_events_;
    bool printed_sample_{false};

    std::uint64_t tokens_{0}, nodes_{0}, anomalies_{0}, nan_{0}, inf_{0}, explode_{0};
    double total_token_ms_{0};
    std::map<LayerType, Agg> by_type_;
    std::map<int, Agg>       by_block_;
};

}  // namespace llmscope
