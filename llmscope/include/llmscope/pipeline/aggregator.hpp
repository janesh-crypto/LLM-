#pragma once
#include "../core/enums.hpp"
#include "../core/types.hpp"
#include "../history/ring_buffer.hpp"
#include "../transport/producer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>
#include <unordered_map>

namespace llmscope {

// Concrete capacities for the pipeline. Tune here; everything else is generic.
using EventQueue   = SpscEventQueue<(1u << 14)>;            // ~16k events in flight
using EventHistory = HistoryRing<TraceEvent, (1u << 16)>;   // ~65k event history

struct AggregatorParams {
    double alpha       = 0.05;  // EWMA smoothing for per-layer latency
    double k_sigma     = 4.0;   // spike threshold in std devs above the mean
    double rel_std_floor = 0.10;// floor std at 10% of |mean| so a near-zero early
                                // variance estimate cannot manufacture false spikes
    std::uint64_t warmup = 20;  // samples per layer before spike detection arms
    std::chrono::microseconds idle_sleep{50};
};

struct AggregatorSnapshot {
    std::uint64_t processed{0};
    std::uint64_t dropped{0};
    std::uint64_t spikes{0};
    std::uint64_t nan_events{0};
    std::uint64_t inf_events{0};
    std::uint64_t exploded{0};
};

// Drains the SPSC queue on a background thread, maintains per-layer rolling latency
// statistics, tags latency-spike anomalies (the Phase-1 "reserved" flag, now live),
// and writes finished events into the multi-reader history ring. Single owner of
// the rolling-stats map, so no locking is needed inside.
class Aggregator {
public:
    Aggregator(EventQueue& in, EventHistory& hist, AggregatorParams params = {})
        : in_(in), hist_(hist), params_(params),
          worker_([this](std::stop_token st) { run(st); }) {}

    ~Aggregator() { stop(); }

    Aggregator(const Aggregator&)            = delete;
    Aggregator& operator=(const Aggregator&) = delete;

    void stop() noexcept {
        if (worker_.joinable()) {
            worker_.request_stop();
            worker_.join();
        }
    }

    [[nodiscard]] AggregatorSnapshot snapshot() const noexcept {
        AggregatorSnapshot s;
        s.processed  = processed_.load(std::memory_order_relaxed);
        s.dropped    = in_.dropped();
        s.spikes     = spikes_.load(std::memory_order_relaxed);
        s.nan_events = nan_.load(std::memory_order_relaxed);
        s.inf_events = inf_.load(std::memory_order_relaxed);
        s.exploded   = exploded_.load(std::memory_order_relaxed);
        return s;
    }

private:
    struct Roll { double mean{0}, var{0}; std::uint64_t n{0}; };

    void run(std::stop_token st) {
        TraceEvent e;
        while (!st.stop_requested()) {
            bool any = false;
            while (in_.try_pop(e)) { any = true; process(e); }
            if (!any) std::this_thread::sleep_for(params_.idle_sleep);
        }
        while (in_.try_pop(e)) process(e);  // final drain
    }

    void process(TraceEvent& e) {
        const double x = static_cast<double>(e.latency_ms());
        Roll& r = roll_[e.layer_id];

        // Test against the ESTABLISHED baseline first, then fold the sample in.
        // Updating before testing would let a large spike inflate its own variance
        // and mask itself, so order matters here.
        if (r.n >= params_.warmup) {
            const double eff_std = std::max(std::sqrt(r.var),
                                            params_.rel_std_floor * std::fabs(r.mean));
            const double thresh = r.mean + params_.k_sigma * eff_std;
            if (x > thresh) {
                e.anomaly |= Anomaly_LatencySpike;
                spikes_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        if (r.n == 0) {
            r.mean = x;
            r.var  = 0.0;
        } else {
            const double d = x - r.mean;
            r.mean += params_.alpha * d;
            r.var   = (1.0 - params_.alpha) * (r.var + params_.alpha * d * d);
        }
        ++r.n;

        if (e.anomaly & Anomaly_HasNaN)    nan_.fetch_add(1, std::memory_order_relaxed);
        if (e.anomaly & Anomaly_HasInf)    inf_.fetch_add(1, std::memory_order_relaxed);
        if (e.anomaly & Anomaly_Explosion) exploded_.fetch_add(1, std::memory_order_relaxed);

        hist_.push(e);
        processed_.fetch_add(1, std::memory_order_relaxed);
    }

    EventQueue&       in_;
    EventHistory&     hist_;
    AggregatorParams  params_;

    std::unordered_map<std::uint32_t, Roll> roll_;  // owned by worker thread only

    std::atomic<std::uint64_t> processed_{0}, spikes_{0}, nan_{0}, inf_{0}, exploded_{0};

    std::jthread worker_;  // declared last: starts after all members are built
};

}  // namespace llmscope
