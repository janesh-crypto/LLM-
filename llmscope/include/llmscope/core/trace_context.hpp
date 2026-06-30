#pragma once
#include "types.hpp"
#include <array>
#include <cstdint>
#include <random>

namespace llmscope {

// Mints OpenTelemetry-compatible ids. Not cryptographic; a fast PRNG is fine for
// trace correlation. Ids are guaranteed non-zero (OTel forbids all-zero ids).
class TraceContextManager {
public:
    explicit TraceContextManager(std::uint64_t seed = std::random_device{}())
        : rng_(seed ? seed : 0x9E3779B97F4A7C15ull) {}

    [[nodiscard]] TraceId new_trace_id() { TraceId id; fill(id.bytes); return id; }
    [[nodiscard]] SpanId  new_span_id()  { SpanId  id; fill(id.bytes); return id; }

    // Root span of a generation request.
    [[nodiscard]] SpanContext start_request() {
        SpanContext c;
        c.trace  = new_trace_id();
        c.span   = new_span_id();
        c.parent = SpanId{};  // no parent
        c.flags  = 0x01;
        return c;
    }

    // Child span: same trace, fresh span id, parent points at the given span.
    [[nodiscard]] SpanContext start_child(const SpanContext& parent) {
        SpanContext c;
        c.trace  = parent.trace;
        c.span   = new_span_id();
        c.parent = parent.span;
        c.flags  = parent.flags;
        return c;
    }

private:
    template <std::size_t N>
    void fill(std::array<std::uint8_t, N>& out) {
        bool nonzero = false;
        for (std::size_t i = 0; i < N; i += 8) {
            const std::uint64_t r = rng_();
            for (std::size_t j = 0; j < 8 && (i + j) < N; ++j) {
                out[i + j] = static_cast<std::uint8_t>((r >> (8 * j)) & 0xFF);
                nonzero |= out[i + j] != 0;
            }
        }
        if (!nonzero) out[0] = 0x01;  // never all-zero
    }

    std::mt19937_64 rng_;
};

}  // namespace llmscope
