#include <catch2/catch_test_macros.hpp>

#include "llmscope/adapters/name_grammar.hpp"
#include "llmscope/core/intern.hpp"
#include "llmscope/core/trace_context.hpp"
#include "llmscope/core/types.hpp"
#include "llmscope/instrumentation/stats.hpp"

#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

using namespace llmscope;

TEST_CASE("node-name grammar classifies llama.cpp tensors", "[grammar]") {
    CHECK(parse_node_name("attn_norm-0").type         == LayerType::Norm);
    CHECK(parse_node_name("attn_norm-0").layer_index   == 0);
    CHECK(parse_node_name("ffn_up-12").type            == LayerType::MLP);
    CHECK(parse_node_name("ffn_up-12").layer_index     == 12);
    CHECK(parse_node_name("ffn_norm-3").type           == LayerType::Norm);
    CHECK(parse_node_name("kq_soft_max-5").type        == LayerType::Attention);
    CHECK(parse_node_name("kqv_out-7").type            == LayerType::Attention);
    CHECK(parse_node_name("result_output").type        == LayerType::OutputHead);
    CHECK(parse_node_name("result_output").layer_index == -1);
    CHECK(parse_node_name("result_norm").type          == LayerType::Norm);
    CHECK(parse_node_name("inp_embd").type             == LayerType::Embedding);
    CHECK(parse_node_name("Qcur-1").type               == LayerType::Attention);
    CHECK(parse_node_name("ffn_down-9").layer_index    == 9);
}

TEST_CASE("string interning is stable and deduplicated", "[intern]") {
    StringInternTable t;
    const auto a  = t.intern("attn_norm-0");
    const auto b  = t.intern("ffn_up-0");
    const auto a2 = t.intern("attn_norm-0");
    CHECK(a == a2);
    CHECK(a != b);
    CHECK(t.size() == 2);
    CHECK(t.resolve(a) == "attn_norm-0");
    CHECK(t.resolve(b) == "ffn_up-0");
}

TEST_CASE("activation stats are correct on a known buffer", "[stats]") {
    const std::vector<float> x = {-2.0f, 0.0f, 0.0f, 2.0f};
    const auto r = compute_stats(x);
    REQUIRE(r.stats.valid);
    CHECK(r.stats.min == -2.0f);
    CHECK(r.stats.max ==  2.0f);
    CHECK(std::fabs(r.stats.mean) < 1e-6f);
    CHECK(r.stats.sparsity == 0.5f);                 // two zeros of four
    CHECK((r.flags & Anomaly_Explosion) == 0u);
}

TEST_CASE("stats flag NaN, Inf, and explosions", "[stats][anomaly]") {
    const std::vector<float> x = {1.0f, std::nanf(""),
                                  std::numeric_limits<float>::infinity(), 5.0e4f};
    const auto r = compute_stats(x);
    CHECK((r.flags & Anomaly_HasNaN));
    CHECK((r.flags & Anomaly_HasInf));
    CHECK((r.flags & Anomaly_Explosion));
}

TEST_CASE("empty buffer yields invalid stats", "[stats]") {
    const auto r = compute_stats({});
    CHECK_FALSE(r.stats.valid);
}

TEST_CASE("trace context builds a coherent parent-child hierarchy", "[otel]") {
    TraceContextManager m(12345);
    const auto req   = m.start_request();
    const auto child = m.start_child(req);
    CHECK(child.trace.bytes  == req.trace.bytes);    // same trace
    CHECK(child.span.bytes   != req.span.bytes);     // distinct span
    CHECK(child.parent.bytes == req.span.bytes);     // parent links up
    bool any = false; for (const auto by : req.trace.bytes) any |= (by != 0);
    CHECK(any);                                      // non-zero id
    CHECK(traceparent(req).size() == 55);            // 00-<32>-<16>-<2>
}

TEST_CASE("TraceEvent is trivially copyable (lock-free contract)", "[types]") {
    STATIC_REQUIRE(std::is_trivially_copyable_v<TraceEvent>);
}
