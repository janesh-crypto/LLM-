#pragma once
#include "enums.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

namespace llmscope {

// ---- OpenTelemetry-style trace context -------------------------------------
// 128-bit trace id per request, 64-bit span id per token / layer / op span.
struct TraceId { std::array<std::uint8_t, 16> bytes{}; };
struct SpanId  { std::array<std::uint8_t, 8>  bytes{}; };

struct SpanContext {
    TraceId trace{};
    SpanId  span{};
    SpanId  parent{};
    std::uint8_t flags{1};  // 0x01 = sampled (W3C trace-flags)
};

// ---- Tensor metadata -------------------------------------------------------
struct TensorShape {
    std::array<std::int64_t, 4> dims{0, 0, 0, 0};
    std::uint8_t rank{0};
    DType        dtype{DType::Other};

    [[nodiscard]] constexpr std::int64_t elements() const noexcept {
        std::int64_t n = (rank == 0) ? 0 : 1;
        for (std::uint8_t i = 0; i < rank && i < 4; ++i) n *= dims[i];
        return n;
    }
};

// ---- Activation statistics -------------------------------------------------
struct ActivationStats {
    float mean{0}, stddev{0}, min{0}, max{0}, sparsity{0};
    bool  valid{false};  // false when not computed (e.g. quantized / non-contiguous)
};

// ---- The hot-path event ----------------------------------------------------
// Deliberately trivially copyable: NO std::string, NO owning pointers. The layer
// name is interned to layer_id (see StringInternTable). This is precisely what
// makes lock-free overwrite-in-place ring buffers safe in later phases: a reader
// can be mid-read of a slot the writer overwrites without any heap UAF.
struct TraceEvent {
    std::uint64_t seq{0};
    SpanContext   ctx{};
    std::uint32_t session_id{0};
    std::uint32_t layer_id{0};      // interned node name -> StringInternTable
    std::int32_t  layer_index{-1};  // transformer block index, -1 for globals
    LayerType     type{LayerType::Unknown};
    DeviceType    device{DeviceType::CPU};
    std::uint64_t start_ns{0};
    std::uint64_t end_ns{0};
    TensorShape   in_shape{};
    TensorShape   out_shape{};
    ActivationStats stats{};
    std::uint32_t token_index{0};
    std::uint32_t anomaly{Anomaly_None};

    [[nodiscard]] constexpr float latency_ms() const noexcept {
        return (end_ns >= start_ns) ? static_cast<float>(end_ns - start_ns) / 1.0e6f : 0.0f;
    }
};

// The design contract, enforced at compile time. If anyone reintroduces a
// std::string (or any non-trivial member), the build breaks here on purpose.
static_assert(std::is_trivially_copyable_v<TraceEvent>,
              "TraceEvent must stay trivially copyable for lock-free overwrite safety");

// ---- ID formatting helpers (not hot path; may allocate) --------------------
[[nodiscard]] inline std::string to_hex(std::span<const std::uint8_t> b) {
    static constexpr char d[] = "0123456789abcdef";
    std::string s(b.size() * 2, '0');
    for (std::size_t i = 0; i < b.size(); ++i) {
        s[2 * i]     = d[(b[i] >> 4) & 0xF];
        s[2 * i + 1] = d[b[i] & 0xF];
    }
    return s;
}
[[nodiscard]] inline std::string to_hex(const TraceId& id) { return to_hex(id.bytes); }
[[nodiscard]] inline std::string to_hex(const SpanId& id)  { return to_hex(id.bytes); }

// W3C traceparent string: "00-<trace:32hex>-<span:16hex>-<flags:2hex>".
[[nodiscard]] inline std::string traceparent(const SpanContext& c) {
    static constexpr char d[] = "0123456789abcdef";
    char fl[3] = {d[(c.flags >> 4) & 0xF], d[c.flags & 0xF], '\0'};
    return "00-" + to_hex(c.trace) + "-" + to_hex(c.span) + "-" + fl;
}

}  // namespace llmscope
