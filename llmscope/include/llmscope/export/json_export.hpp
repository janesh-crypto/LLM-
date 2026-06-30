#pragma once
#include "../core/intern.hpp"
#include "../core/types.hpp"
#include <ostream>
#include <span>
#include <string>
#include <string_view>

namespace llmscope {
namespace detail {

// Minimal RFC 8259 string escaping. Hand-rolled so export carries no third-party
// JSON dependency; swap for nlohmann in Phase 6 proper if richer output is needed.
inline void json_escape(std::ostream& os, std::string_view s) {
    os << '"';
    for (const char c : s) {
        switch (c) {
            case '"':  os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\n': os << "\\n";  break;
            case '\t': os << "\\t";  break;
            case '\r': os << "\\r";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    static constexpr char d[] = "0123456789abcdef";
                    os << "\\u00" << d[(c >> 4) & 0xF] << d[c & 0xF];
                } else {
                    os << c;
                }
        }
    }
    os << '"';
}

}  // namespace detail

// JSON array of trace events. Each event includes its W3C traceparent so the
// stream can be correlated in any OpenTelemetry-aware viewer.
inline void to_json(std::ostream& os, std::span<const TraceEvent> events,
                    const StringInternTable& names) {
    os << "[\n";
    for (std::size_t i = 0; i < events.size(); ++i) {
        const auto& e = events[i];
        os << "  {";
        os << "\"seq\":" << e.seq;
        os << ",\"traceparent\":"; detail::json_escape(os, traceparent(e.ctx));
        os << ",\"parent_span\":"; detail::json_escape(os, to_hex(e.ctx.parent));
        os << ",\"session\":" << e.session_id;
        os << ",\"token\":" << e.token_index;
        os << ",\"layer\":"; detail::json_escape(os, names.resolve(e.layer_id));
        os << ",\"block\":" << e.layer_index;
        os << ",\"type\":"; detail::json_escape(os, to_string(e.type));
        os << ",\"device\":"; detail::json_escape(os, to_string(e.device));
        os << ",\"latency_ms\":" << e.latency_ms();
        os << ",\"shape\":[" << e.out_shape.dims[0] << ',' << e.out_shape.dims[1] << ','
           << e.out_shape.dims[2] << ',' << e.out_shape.dims[3] << "]";
        os << ",\"dtype\":"; detail::json_escape(os, to_string(e.out_shape.dtype));
        if (e.stats.valid) {
            os << ",\"stats\":{\"mean\":" << e.stats.mean << ",\"stddev\":" << e.stats.stddev
               << ",\"min\":" << e.stats.min << ",\"max\":" << e.stats.max
               << ",\"sparsity\":" << e.stats.sparsity << "}";
        } else {
            os << ",\"stats\":null";
        }
        os << ",\"anomaly\":" << e.anomaly;
        os << "}" << (i + 1 < events.size() ? "," : "") << "\n";
    }
    os << "]\n";
}

}  // namespace llmscope
