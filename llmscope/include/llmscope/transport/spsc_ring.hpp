#pragma once
#include <array>
#include <atomic>
#include <cstddef>

namespace llmscope {

// Single-producer / single-consumer bounded lock-free queue (Lamport ring).
// The inference thread is the sole producer; the aggregator thread is the sole
// consumer. Indices are monotonic (never wrapped) and masked into the buffer, so
// `tail - head` is the live count. Push fails (returns false) when full rather
// than blocking: the inference thread must NEVER stall on instrumentation.
//
// Memory ordering: producer publishes a slot by storing `tail_` with release;
// consumer observes it by loading `tail_` with acquire, which orders the slot
// write before the slot read. Symmetric for head_. head_ and tail_ sit on
// separate cache lines to avoid false sharing between the two threads.
template <class T, std::size_t Capacity>
class SpscRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2,
                  "Capacity must be a power of two >= 2");
    static constexpr std::size_t kMask = Capacity - 1;

public:
    [[nodiscard]] bool try_push(const T& v) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        const std::size_t h = head_.load(std::memory_order_acquire);
        if (t - h >= Capacity) return false;            // full
        buf_[t & kMask] = v;
        tail_.store(t + 1, std::memory_order_release);  // publish
        return true;
    }

    [[nodiscard]] bool try_pop(T& out) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        if (h == t) return false;                       // empty
        out = buf_[h & kMask];
        head_.store(h + 1, std::memory_order_release);  // consume
        return true;
    }

    [[nodiscard]] std::size_t size_approx() const noexcept {
        return tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire);
    }
    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return Capacity; }

private:
    alignas(64) std::atomic<std::size_t> head_{0};  // consumer cursor
    alignas(64) std::atomic<std::size_t> tail_{0};  // producer cursor
    alignas(64) std::array<T, Capacity> buf_{};
};

}  // namespace llmscope
