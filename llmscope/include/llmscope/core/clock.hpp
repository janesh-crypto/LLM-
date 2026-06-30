#pragma once
#include <chrono>
#include <cstdint>

namespace llmscope {

// Monotonic nanosecond clock used for all latency measurement. steady_clock is
// guaranteed monotonic (never jumps backward), which matters because we subtract
// timestamps to get latencies.
[[nodiscard]] inline std::uint64_t now_ns() noexcept {
    using namespace std::chrono;
    return static_cast<std::uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

}  // namespace llmscope
