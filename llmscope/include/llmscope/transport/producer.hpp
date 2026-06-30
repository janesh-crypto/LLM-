#pragma once
#include "../core/types.hpp"
#include "spsc_ring.hpp"
#include <atomic>
#include <cstdint>

namespace llmscope {

// Abstract write end the adapter targets when streaming. Keeping this virtual (one
// indirect call per graph node) is negligible next to a matmul, and it decouples
// the adapter from the concrete queue type.
class TraceProducer {
public:
    virtual ~TraceProducer() = default;
    [[nodiscard]] virtual bool try_push(const TraceEvent& e) noexcept = 0;
    [[nodiscard]] virtual std::uint64_t dropped() const noexcept = 0;
};

// Concrete SPSC event queue. Producer = inference thread, consumer = aggregator.
// Drops (and counts) on overflow so the producer never blocks.
template <std::size_t Capacity = (1u << 14)>
class SpscEventQueue final : public TraceProducer {
public:
    [[nodiscard]] bool try_push(const TraceEvent& e) noexcept override {
        if (!ring_.try_push(e)) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        return true;
    }
    [[nodiscard]] bool try_pop(TraceEvent& e) noexcept { return ring_.try_pop(e); }
    [[nodiscard]] std::uint64_t dropped() const noexcept override {
        return dropped_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t size_approx() const noexcept { return ring_.size_approx(); }

private:
    SpscRing<TraceEvent, Capacity> ring_;
    std::atomic<std::uint64_t>     dropped_{0};
};

}  // namespace llmscope
