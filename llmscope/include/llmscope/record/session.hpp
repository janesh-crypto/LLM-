#pragma once
#include "../core/types.hpp"
#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace llmscope {

// Copy out only the events belonging to one session. Every TraceEvent carries a
// session_id, so multi-session tracing is just filtering one stream (or running a
// SessionRegistry of per-session histories).
[[nodiscard]] inline std::vector<TraceEvent> filter_session(std::span<const TraceEvent> events,
                                                            std::uint32_t session_id) {
    std::vector<TraceEvent> out;
    for (const auto& e : events) if (e.session_id == session_id) out.push_back(e);
    return out;
}

struct SessionStat { std::uint64_t events{0}; double total_ms{0.0}; };

// Per-session tallies for a multi-session overview.
[[nodiscard]] inline std::map<std::uint32_t, SessionStat> session_overview(
    std::span<const TraceEvent> events) {
    std::map<std::uint32_t, SessionStat> m;
    for (const auto& e : events) {
        auto& s = m[e.session_id];
        s.events++;
        s.total_ms += e.latency_ms();
    }
    return m;
}

}  // namespace llmscope
