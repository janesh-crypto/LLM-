#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>

namespace llmscope {

// Multi-reader overwrite history buffer. Single writer (the aggregator), many
// concurrent readers (exporters, TUI). Because TraceEvent is a trivially-copyable
// POD, each slot is guarded by a per-slot seqlock: the writer bumps the version to
// odd before writing and to even after, and a reader retries if the version is odd
// or changed across its copy. This detects torn reads without ever blocking the
// writer.
//
// Note: the payload copy is a memcpy of a trivially-copyable type bracketed by
// acquire/release fences (the classic seqlock idiom). This is the standard,
// battle-tested pattern; the trivially-copyable contract on TraceEvent is exactly
// what makes it sound here.
template <class T, std::size_t Capacity>
class HistoryRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2,
                  "Capacity must be a power of two >= 2");
    static constexpr std::size_t kMask = Capacity - 1;

    struct Slot {
        std::atomic<std::uint64_t> ver{0};
        T data{};
    };

public:
    // Single-writer push. Overwrites the oldest slot once full.
    void push(const T& v) noexcept {
        const std::uint64_t pos = write_pos_.load(std::memory_order_relaxed);
        Slot& s = slots_[pos & kMask];
        const std::uint64_t v0 = s.ver.load(std::memory_order_relaxed);
        s.ver.store(v0 + 1, std::memory_order_release);     // odd: write in progress
        std::atomic_thread_fence(std::memory_order_release);
        s.data = v;
        std::atomic_thread_fence(std::memory_order_release);
        s.ver.store(v0 + 2, std::memory_order_release);     // even: committed
        write_pos_.store(pos + 1, std::memory_order_release);
    }

    // Copy the most recent up-to-max_n events into `out`, oldest-first. Best-effort
    // consistent: any slot caught mid-write is retried a bounded number of times.
    std::size_t snapshot(std::vector<T>& out, std::size_t max_n) const {
        const std::uint64_t wpos = write_pos_.load(std::memory_order_acquire);
        const std::size_t avail = (wpos < Capacity) ? static_cast<std::size_t>(wpos) : Capacity;
        const std::size_t n = (max_n < avail) ? max_n : avail;
        out.clear();
        out.reserve(n);
        for (std::uint64_t i = wpos - n; i < wpos; ++i) {
            T tmp;
            if (read_slot(static_cast<std::size_t>(i & kMask), tmp)) out.push_back(tmp);
        }
        return out.size();
    }

    [[nodiscard]] std::uint64_t total_written() const noexcept {
        return write_pos_.load(std::memory_order_acquire);
    }
    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return Capacity; }

private:
    bool read_slot(std::size_t idx, T& out) const {
        const Slot& s = slots_[idx];
        for (int tries = 0; tries < 16; ++tries) {
            const std::uint64_t v1 = s.ver.load(std::memory_order_acquire);
            if (v1 & 1u) continue;  // writer mid-update
            std::memcpy(&out, &s.data, sizeof(T));
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t v2 = s.ver.load(std::memory_order_acquire);
            if (v1 == v2 && v1 != 0) return true;  // stable and initialized
            if (v1 == 0) return false;             // never written
        }
        return false;
    }

    alignas(64) std::atomic<std::uint64_t> write_pos_{0};
    std::array<Slot, Capacity> slots_{};
};

}  // namespace llmscope
