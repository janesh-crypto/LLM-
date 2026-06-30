#include <catch2/catch_test_macros.hpp>

#include "llmscope/export/csv_export.hpp"
#include "llmscope/export/json_export.hpp"
#include "llmscope/history/ring_buffer.hpp"
#include "llmscope/pipeline/aggregator.hpp"
#include "llmscope/transport/spsc_ring.hpp"

#include <atomic>
#include <memory>
#include <sstream>
#include <thread>
#include <vector>

using namespace llmscope;

TEST_CASE("spsc ring preserves order and reports full/empty", "[spsc]") {
    SpscRing<int, 4> r;
    int v = 0;
    CHECK_FALSE(r.try_pop(v));               // empty
    CHECK(r.try_push(1)); CHECK(r.try_push(2)); CHECK(r.try_push(3));
    CHECK(r.try_push(4)); CHECK_FALSE(r.try_push(5));  // full (capacity 4)
    CHECK(r.try_pop(v)); CHECK(v == 1);
    CHECK(r.try_pop(v)); CHECK(v == 2);
    CHECK(r.try_push(5));                    // room again
    CHECK(r.try_pop(v)); CHECK(v == 3);
    CHECK(r.try_pop(v)); CHECK(v == 4);
    CHECK(r.try_pop(v)); CHECK(v == 5);
    CHECK_FALSE(r.try_pop(v));
}

TEST_CASE("spsc ring is correct under concurrent producer/consumer", "[spsc][threads]") {
    SpscRing<std::uint64_t, 1024> r;
    constexpr std::uint64_t N = 500000;
    std::vector<std::uint64_t> got;
    got.reserve(N);

    std::thread producer([&] {
        for (std::uint64_t i = 0; i < N; ++i)
            while (!r.try_push(i)) std::this_thread::yield();
    });
    std::uint64_t v;
    while (got.size() < N) { if (r.try_pop(v)) got.push_back(v); else std::this_thread::yield(); }
    producer.join();

    REQUIRE(got.size() == N);
    bool ordered = true;
    for (std::uint64_t i = 0; i < N; ++i) ordered &= (got[i] == i);
    CHECK(ordered);  // SPSC is FIFO, so values arrive strictly 0..N-1
}

TEST_CASE("history ring returns the most recent events oldest-first", "[history]") {
    HistoryRing<int, 8> h;
    for (int i = 0; i < 20; ++i) h.push(i);   // overwrites; keeps last 8
    std::vector<int> out;
    h.snapshot(out, 8);
    REQUIRE(out.size() == 8);
    for (int i = 0; i < 8; ++i) CHECK(out[i] == 12 + i);  // 12..19
}

TEST_CASE("history ring seqlock yields no torn reads under contention", "[history][threads]") {
    HistoryRing<TraceEvent, 256> h;
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> reads{0}, torn{0};

    auto reader = [&] {
        std::vector<TraceEvent> snap;
        while (!stop.load(std::memory_order_relaxed)) {
            h.snapshot(snap, 64);
            for (const auto& e : snap) {
                ++reads;
                // Invariants the writer always maintains together. A torn read that
                // spliced two different writes would break one of these.
                const bool ok = (e.token_index == static_cast<std::uint32_t>(e.seq)) &&
                                (e.layer_index == static_cast<std::int32_t>(e.seq & 0x7fffffff)) &&
                                (e.end_ns - e.start_ns == 7);
                if (!ok) ++torn;
            }
        }
    };

    std::thread r1(reader), r2(reader), r3(reader);
    for (std::uint64_t i = 1; i <= 2000000; ++i) {
        TraceEvent e;
        e.seq = i;
        e.token_index = static_cast<std::uint32_t>(i);
        e.layer_index = static_cast<std::int32_t>(i & 0x7fffffff);
        e.start_ns = i * 2;
        e.end_ns   = i * 2 + 7;
        h.push(e);
    }
    stop.store(true, std::memory_order_relaxed);
    r1.join(); r2.join(); r3.join();

    INFO("reads observed: " << reads.load());
    CHECK(reads.load() > 0);
    CHECK(torn.load() == 0);
}

TEST_CASE("aggregator flags latency spikes and writes history", "[aggregator][threads]") {
    auto qp = std::make_unique<EventQueue>();
    auto hp = std::make_unique<EventHistory>();
    EventQueue&   q    = *qp;
    EventHistory& hist = *hp;
    {
        AggregatorParams p;
        p.warmup = 10; p.k_sigma = 4.0;
        Aggregator agg(q, hist, p);

        // 60 steady ~1.0 ms events on one layer, then one 50 ms outlier.
        auto mk = [](std::uint64_t seq, std::uint64_t ns) {
            TraceEvent e; e.seq = seq; e.layer_id = 7; e.layer_index = 0;
            e.type = LayerType::Attention; e.start_ns = 0; e.end_ns = ns; return e;
        };
        for (std::uint64_t i = 0; i < 60; ++i)
            while (!q.try_push(mk(i, 1'000'000))) std::this_thread::yield();
        while (!q.try_push(mk(60, 50'000'000))) std::this_thread::yield();  // the spike

        // let the worker drain before it is stopped by scope exit
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }  // Aggregator dtor stops + final-drains here

    const std::uint64_t total = hist.total_written();
    CHECK(total == 61);

    std::vector<TraceEvent> snap;
    hist.snapshot(snap, 100);
    std::uint64_t spikes = 0;
    for (const auto& e : snap) if (e.anomaly & Anomaly_LatencySpike) ++spikes;
    CHECK(spikes >= 1);  // the 50 ms outlier must be flagged
}

TEST_CASE("json and csv exporters emit expected fields", "[export]") {
    StringInternTable names;
    TraceEvent e;
    e.seq = 42; e.layer_id = names.intern("ffn_up-3"); e.layer_index = 3;
    e.type = LayerType::MLP; e.device = DeviceType::CUDA;
    e.start_ns = 0; e.end_ns = 2'000'000;  // 2 ms
    e.out_shape.dims = {4096, 1, 1, 1}; e.out_shape.rank = 1; e.out_shape.dtype = DType::F32;
    e.stats = {0.1f, 0.5f, -1.0f, 1.0f, 0.25f, true};
    std::vector<TraceEvent> evs = {e};

    std::ostringstream js; to_json(js, evs, names);
    const std::string j = js.str();
    CHECK(j.find("\"layer\":\"ffn_up-3\"") != std::string::npos);
    CHECK(j.find("\"type\":\"mlp\"") != std::string::npos);
    CHECK(j.find("\"device\":\"cuda\"") != std::string::npos);
    CHECK(j.find("\"block\":3") != std::string::npos);
    CHECK(j.find("\"sparsity\":0.25") != std::string::npos);

    std::ostringstream cs; to_csv(cs, evs, names);
    const std::string c = cs.str();
    CHECK(c.find("seq,trace_id") == 0);            // header first
    CHECK(c.find("ffn_up-3") != std::string::npos);
    CHECK(c.find(",mlp,") != std::string::npos);
}
