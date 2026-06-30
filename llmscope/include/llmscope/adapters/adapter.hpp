#pragma once
#include "../core/types.hpp"
#include <span>
#include <string>

namespace llmscope {

// A logical "token span" record produced by the Tier-1 decode bracket. This is a
// display/transport struct (not on the per-node hot path), so a std::string here
// is fine.
struct TokenRecord {
    std::uint32_t index{0};
    SpanContext   ctx{};
    std::uint64_t start_ns{0};
    std::uint64_t end_ns{0};
    int           token{-1};
    std::string   piece;             // decoded text ("[prompt]" for prefill)
    bool          is_prefill{false};

    [[nodiscard]] float latency_ms() const noexcept {
        return (end_ns >= start_ns) ? static_cast<float>(end_ns - start_ns) / 1.0e6f : 0.0f;
    }
};

// Backend-agnostic instrumentation source. Concrete adapters (llama.cpp, ONNX,
// Torch, ...) emit the same TraceEvent stream, so nothing downstream changes when
// a new runtime is added.
class TracingAdapter {
public:
    virtual ~TracingAdapter() = default;
    [[nodiscard]] virtual std::span<const TraceEvent> events() const noexcept = 0;
    virtual void clear() noexcept = 0;
};

// A consumer of the trace stream. In Phase 1 this is StdoutSink; later phases add
// ring-buffer, exporter, websocket, and recorder sinks behind this same contract.
class Sink {
public:
    virtual ~Sink() = default;
    virtual void consume(const TokenRecord& token, std::span<const TraceEvent> events) = 0;
    virtual void finalize() {}
};

}  // namespace llmscope
