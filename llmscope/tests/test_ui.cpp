#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "llmscope/ui/dashboard_model.hpp"
#include <vector>

using namespace llmscope;
using Catch::Approx;

namespace {
TraceEvent ev(LayerType t, int blk, double ms, std::uint32_t anomaly = 0, std::uint64_t seq = 0) {
    TraceEvent e;
    e.seq = seq; e.type = t; e.layer_index = blk;
    e.start_ns = 0; e.end_ns = static_cast<std::uint64_t>(ms * 1.0e6);
    e.anomaly = anomaly;
    return e;
}
}  // namespace

TEST_CASE("dashboard model aggregates by type, block, and anomaly", "[ui]") {
    std::vector<TraceEvent> w = {
        ev(LayerType::Attention, 0, 1.0, 0, 1),
        ev(LayerType::MLP,       0, 2.0, 0, 2),
        ev(LayerType::Attention, 1, 1.0, 0, 3),
        ev(LayerType::MLP,       1, 4.0, Anomaly_LatencySpike, 4),
        ev(LayerType::Norm,      0, 0.5, 0, 5),
    };
    AggregatorSnapshot agg; agg.processed = 5; agg.spikes = 1;
    const auto m = build_dashboard_model(w, agg, 1.0);

    CHECK(m.window_events == 5);
    CHECK(m.window_total_ms == Approx(8.5));
    CHECK(m.events_per_sec == Approx(5.0));

    // block 1 total = 1.0 + 4.0 = 5.0 beats block 0 total = 2.0 + 1.0 + 0.5 = 3.5
    REQUIRE(m.top_blocks.size() == 2);
    CHECK(m.top_blocks[0].block == 1);
    CHECK(m.top_blocks[0].total_ms == Approx(5.0));
    CHECK(m.max_block_ms == Approx(5.0));

    // by_type contains attention(2), mlp(2), norm(1)
    std::uint64_t attn = 0, mlp = 0, norm = 0;
    for (const auto& r : m.by_type) {
        if (r.type == LayerType::Attention) attn = r.count;
        if (r.type == LayerType::MLP)       { mlp = r.count; CHECK(r.total_ms == Approx(6.0)); }
        if (r.type == LayerType::Norm)      norm = r.count;
    }
    CHECK(attn == 2); CHECK(mlp == 2); CHECK(norm == 1);

    REQUIRE(m.recent_anomalies.size() == 1);
    CHECK((m.recent_anomalies[0].flags & Anomaly_LatencySpike));
    CHECK(m.recent_anomalies[0].block == 1);
}
