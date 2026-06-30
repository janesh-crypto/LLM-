#pragma once
#include "../core/enums.hpp"
#include "../core/types.hpp"
#include "../pipeline/aggregator.hpp"  // AggregatorSnapshot
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace llmscope {

// Pure "view state" for the dashboard. Computed from a history snapshot plus the
// aggregator's counters. Deliberately free of any TUI dependency so the data prep
// is unit-testable without a terminal; the FTXUI layer only renders this.

struct LayerTypeRow { LayerType type; std::uint64_t count; double total_ms; double avg_ms; };
struct BlockRow     { int block; std::uint64_t count; double total_ms; };
struct AnomalyRow   {
    std::uint64_t seq; std::uint32_t token; std::uint32_t layer_id;
    LayerType type; int block; float latency_ms; std::uint32_t flags;
};

struct DashboardModel {
    std::uint64_t      window_events{0};
    double             window_total_ms{0.0};
    double             events_per_sec{0.0};
    AggregatorSnapshot agg{};
    std::vector<LayerTypeRow> by_type;            // present types, enum order
    std::vector<BlockRow>     top_blocks;         // descending by total_ms
    std::vector<AnomalyRow>   recent_anomalies;   // most-recent first
    double             max_block_ms{0.0};         // for gauge scaling
};

[[nodiscard]] inline DashboardModel build_dashboard_model(
    std::span<const TraceEvent> window, const AggregatorSnapshot& agg,
    double uptime_sec, std::size_t top_n = 8, std::size_t anomaly_n = 12) {
    DashboardModel m;
    m.agg = agg;
    m.window_events = window.size();
    m.events_per_sec = (uptime_sec > 0.0) ? static_cast<double>(agg.processed) / uptime_sec : 0.0;

    std::array<LayerTypeRow, 7> bytype{};
    for (int i = 0; i < 7; ++i) bytype[i] = {static_cast<LayerType>(i), 0, 0.0, 0.0};

    std::unordered_map<int, BlockRow> blocks;
    for (const auto& e : window) {
        const double ms = e.latency_ms();
        m.window_total_ms += ms;
        const auto idx = static_cast<std::size_t>(e.type);
        if (idx < bytype.size()) { bytype[idx].count++; bytype[idx].total_ms += ms; }
        if (e.layer_index >= 0) {
            auto& b = blocks[e.layer_index];
            b.block = e.layer_index; b.count++; b.total_ms += ms;
        }
        if (e.anomaly != Anomaly_None)
            m.recent_anomalies.push_back({e.seq, e.token_index, e.layer_id, e.type,
                                          e.layer_index, e.latency_ms(), e.anomaly});
    }

    for (auto& r : bytype)
        if (r.count) { r.avg_ms = r.total_ms / static_cast<double>(r.count); m.by_type.push_back(r); }

    std::vector<BlockRow> bl;
    bl.reserve(blocks.size());
    for (auto& [k, v] : blocks) bl.push_back(v);
    std::sort(bl.begin(), bl.end(),
              [](const BlockRow& a, const BlockRow& b) { return a.total_ms > b.total_ms; });
    if (bl.size() > top_n) bl.resize(top_n);
    m.max_block_ms = bl.empty() ? 0.0 : bl.front().total_ms;
    m.top_blocks = std::move(bl);

    // window is oldest-first; present anomalies most-recent first.
    std::reverse(m.recent_anomalies.begin(), m.recent_anomalies.end());
    if (m.recent_anomalies.size() > anomaly_n) m.recent_anomalies.resize(anomaly_n);

    return m;
}

}  // namespace llmscope
