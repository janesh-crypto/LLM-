#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "llmscope/instrumentation/stats_fast.hpp"
#include "llmscope/net/websocket.hpp"
#include "llmscope/record/recorder.hpp"
#include "llmscope/record/session.hpp"
#include "llmscope/viz/flamegraph.hpp"
#include "llmscope/viz/heatmap.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace llmscope;
using Catch::Approx;

namespace {
bool stat_eq(const StatResult& a, const StatResult& b) {
    auto fe = [](float x, float y) {
        if (std::isnan(x) && std::isnan(y)) return true;
        return std::fabs(x - y) <= 1e-3f * (1 + std::fabs(x));
    };
    return a.flags == b.flags && a.stats.valid == b.stats.valid &&
           fe(a.stats.mean, b.stats.mean) && fe(a.stats.stddev, b.stats.stddev) &&
           fe(a.stats.min, b.stats.min) && fe(a.stats.max, b.stats.max) &&
           fe(a.stats.sparsity, b.stats.sparsity);
}
}  // namespace

TEST_CASE("compute_stats_fast matches the scalar reference", "[stats_fast]") {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 3.f);
    for (int t = 0; t < 100; ++t) {
        int n = static_cast<int>(rng() % 4000);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        if (t % 7 == 0 && n > 3) v[1] = std::nanf("");
        if (t % 11 == 0 && n > 5) v[2] = std::numeric_limits<float>::infinity();
        if (t % 13 == 0 && n > 7) v[3] = 5e4f;
        CHECK(stat_eq(compute_stats_fast(v), compute_stats(v)));
    }
    CHECK(stat_eq(compute_stats_fast({}), compute_stats({})));
}

TEST_CASE("heatmap quantize + downsample", "[heatmap]") {
    std::vector<float> m = {0, 1, 2, 3};
    const auto h = quantize_heatmap(m, 2, 2, 4);
    CHECK(h.at(0, 0) == 0);
    CHECK(h.at(1, 1) == 3);
    std::vector<float> flat(9, 2.5f);
    const auto hf = quantize_heatmap(flat, 3, 3, 5);
    for (int i = 0; i < 9; ++i) CHECK(hf.levels[i] == 0);
    std::vector<float> big(16);
    for (int i = 0; i < 16; ++i) big[i] = static_cast<float>(i);
    const auto ds = downsample(big, 4, 4, 2, 2);
    CHECK(ds[0] == Approx(2.5f));  // avg of {0,1,4,5}
}

TEST_CASE("flamegraph layout is normalized and ordered", "[flamegraph]") {
    std::vector<TraceEvent> ev;
    auto mk = [](LayerType t, std::uint32_t lid, double ms) {
        TraceEvent e; e.type = t; e.layer_id = lid; e.start_ns = 0;
        e.end_ns = static_cast<std::uint64_t>(ms * 1e6); return e;
    };
    ev.push_back(mk(LayerType::Attention, 1, 2.0));
    ev.push_back(mk(LayerType::Attention, 2, 1.0));
    ev.push_back(mk(LayerType::MLP, 3, 1.0));
    const auto g = build_flamegraph(ev);
    CHECK(g.total_ms == Approx(4.0));
    CHECK(g.frames[0].root);
    CHECK(g.frames[0].w == Approx(1.0));
    double d1 = 0;
    for (const auto& f : g.frames) if (f.depth == 1) d1 += f.w;
    CHECK(d1 == Approx(1.0));
    for (const auto& f : g.frames)
        if (f.depth == 1 && f.type == LayerType::Attention) {
            CHECK(f.x0 == Approx(0.0));   // widest first, leftmost
            CHECK(f.w == Approx(0.75));
        }
}

TEST_CASE("trace recorder round-trips events and names", "[record]") {
    StringInternTable names;
    std::vector<TraceEvent> w;
    for (int i = 0; i < 40; ++i) {
        TraceEvent e; e.seq = i;
        e.layer_id = names.intern(i % 2 ? "ffn_up-0" : "attn_norm-0");
        e.layer_index = i % 4; e.type = static_cast<LayerType>(i % 5);
        e.start_ns = i; e.end_ns = i + 100; e.session_id = i % 3;
        w.push_back(e);
    }
    const std::string path = "/tmp/llmscope_test.trace";
    REQUIRE(write_trace(path, w, names));
    std::vector<TraceEvent> r;
    StringInternTable rn;
    REQUIRE(read_trace(path, r, rn));
    REQUIRE(r.size() == w.size());
    for (std::size_t i = 0; i < r.size(); ++i)
        CHECK(std::memcmp(&r[i], &w[i], sizeof(TraceEvent)) == 0);
    CHECK(rn.size() == names.size());
    CHECK(rn.resolve(w[1].layer_id) == names.resolve(w[1].layer_id));

    const auto ov = session_overview(w);
    std::uint64_t total = 0;
    for (const auto& [k, v] : ov) total += v.events;
    CHECK(total == w.size());
    CHECK(filter_session(w, 0).size() == ov.at(0).events);
}

TEST_CASE("websocket protocol primitives match RFC vectors", "[websocket]") {
    using namespace ws;
    auto b64 = [](const char* s) {
        return base64({reinterpret_cast<const std::uint8_t*>(s), std::strlen(s)});
    };
    CHECK(b64("Man") == "TWFu");
    CHECK(b64("Ma") == "TWE=");
    CHECK(b64("M") == "TQ==");
    CHECK(handshake_accept("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");

    const auto f = encode_text_frame("Hi");
    REQUIRE(f.size() == 4);
    CHECK(f[0] == 0x81);
    CHECK(f[1] == 0x02);
    const auto f126 = encode_text_frame(std::string(126, 'x'));
    CHECK(f126[1] == 126);
    CHECK(f126[2] == 0x00);
    CHECK(f126[3] == 0x7E);
}

#if defined(__unix__) || defined(__APPLE__)
#include "llmscope/net/ws_server.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <string>

TEST_CASE("websocket server completes handshake and pushes a frame", "[websocket][net]") {
    using namespace ws;
    WebSocketServer srv;
    REQUIRE(srv.start(0));
    const std::uint16_t port = srv.port();
    REQUIRE(port != 0);

    const int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(cfd >= 0);
    sockaddr_in a{};
    a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE(::connect(cfd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);

    const std::string req =
        "GET / HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    ::send(cfd, req.data(), req.size(), 0);

    std::string resp; char buf[1024];
    while (resp.find("\r\n\r\n") == std::string::npos) {
        const ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        resp.append(buf, static_cast<std::size_t>(r));
    }
    CHECK(resp.find("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") != std::string::npos);

    srv.broadcast("hello");
    std::uint8_t hdr[2] = {0, 0};
    REQUIRE(::recv(cfd, hdr, 2, MSG_WAITALL) == 2);
    CHECK(hdr[0] == 0x81);
    const std::uint8_t len = hdr[1] & 0x7F;
    REQUIRE(len == 5);
    std::string payload(len, '\0');
    REQUIRE(::recv(cfd, payload.data(), len, MSG_WAITALL) == static_cast<ssize_t>(len));
    CHECK(payload == "hello");

    ::close(cfd);
    srv.stop();
}
#endif
