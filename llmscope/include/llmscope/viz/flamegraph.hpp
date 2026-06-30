#pragma once
#include "../core/enums.hpp"
#include "../core/types.hpp"
#include <algorithm>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llmscope {

// One rectangle in the flame graph. x0 and w are fractions of the total time
// [0,1]. depth 0 = root, 1 = layer type, 2 = individual node.
struct FlameFrame {
    int           depth{0};
    double        x0{0.0}, w{0.0};
    LayerType     type{LayerType::Unknown};
    std::uint32_t layer_id{0};   // valid at depth 2 (interned node name)
    std::uint64_t count{0};
    double        total_ms{0.0};
    bool          root{false};
};

struct FlameGraph {
    double total_ms{0.0};
    std::vector<FlameFrame> frames;  // root first, then depth-1, depth-2, left to right
};

// Aggregated flame graph of a window of node events: root -> layer type -> node.
// Children are ordered widest-first and laid out left to right under their parent.
[[nodiscard]] inline FlameGraph build_flamegraph(std::span<const TraceEvent> ev) {
    FlameGraph g;
    struct TypeAgg {
        double ms{0.0}; std::uint64_t n{0};
        std::unordered_map<std::uint32_t, std::pair<double, std::uint64_t>> nodes;
    };
    std::unordered_map<int, TypeAgg> by_type;
    double total = 0.0;
    for (const auto& e : ev) {
        const double ms = e.latency_ms();
        total += ms;
        auto& t = by_type[static_cast<int>(e.type)];
        t.ms += ms; t.n++;
        auto& nd = t.nodes[e.layer_id];
        nd.first += ms; nd.second++;
    }
    g.total_ms = total;
    if (total <= 0.0) return g;

    g.frames.push_back({0, 0.0, 1.0, LayerType::Unknown, 0,
                        static_cast<std::uint64_t>(ev.size()), total, true});

    std::vector<std::pair<int, const TypeAgg*>> types;
    types.reserve(by_type.size());
    for (const auto& kv : by_type) types.push_back({kv.first, &kv.second});
    std::sort(types.begin(), types.end(),
              [](const auto& a, const auto& b) { return a.second->ms > b.second->ms; });

    double x = 0.0;
    for (const auto& [ti, ta] : types) {
        const double w = ta->ms / total;
        g.frames.push_back({1, x, w, static_cast<LayerType>(ti), 0, ta->n, ta->ms, false});

        std::vector<std::pair<std::uint32_t, std::pair<double, std::uint64_t>>> nodes(
            ta->nodes.begin(), ta->nodes.end());
        std::sort(nodes.begin(), nodes.end(),
                  [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        double nx = x;
        for (const auto& [lid, pr] : nodes) {
            const double nw = pr.first / total;
            g.frames.push_back({2, nx, nw, static_cast<LayerType>(ti), lid, pr.second, pr.first, false});
            nx += nw;
        }
        x += w;
    }
    return g;
}

}  // namespace llmscope
