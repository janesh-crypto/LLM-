#pragma once
#include "../core/intern.hpp"
#include "../core/types.hpp"
#include "../instrumentation/stats.hpp"
#include "../transport/producer.hpp"
#include "adapter.hpp"
#include <cstdint>
#include <span>
#include <vector>

// Forward declaration only: no ggml/llama headers leak into this header, so TUs
// that merely consume the trace stream never pull in the heavy dependency.
struct ggml_tensor;

namespace llmscope {

// Non-invasive llama.cpp adapter. Registered through llama_context_params.cb_eval
// (the public ggml scheduler eval callback) plus a thin bracket around
// llama_decode in Session. Captures per-node timing, shape, dtype, and (for F32,
// contiguous, materialized tensors) activation statistics. Emits one TraceEvent
// per graph node into an internal buffer that Session drains after each decode.
class LlamaCppAdapter : public TracingAdapter {
public:
    struct Options {
        StatThresholds thresholds{};
        bool          capture_stats{true};
        std::int64_t  max_capture_elems{1 << 20};  // cap per-tensor work (bounded)
        DeviceType    default_device{DeviceType::CPU};
    };

    // Two overloads instead of a defaulted Options argument: GCC will not
    // evaluate a nested class's default member initializers inside a default
    // argument of the enclosing class, so the convenience ctor delegates from the
    // .cpp where the class is complete.
    LlamaCppAdapter(std::uint32_t session_id, StringInternTable& names);
    LlamaCppAdapter(std::uint32_t session_id, StringInternTable& names, Options opt);

    // ABI-compatible with ggml_backend_sched_eval_callback:
    //   bool(*)(ggml_tensor* t, bool ask, void* user_data)
    // Pass &eval_callback as cb_eval and `this` as cb_eval_user_data.
    static bool eval_callback(ggml_tensor* t, bool ask, void* user_data);

    // Set the active token span before each llama_decode so emitted node events
    // are parented under the correct token (Tier-1 -> Tier-2 linkage).
    void begin_token(const SpanContext& token_ctx, std::uint32_t token_index) noexcept;

    // Streaming mode (Phase 2+): when a producer is set, finished events are pushed
    // non-blocking into the SPSC queue (drop-on-full) instead of buffered locally,
    // moving all aggregation, history, and formatting off the inference thread.
    // When null (default), events accumulate in events() for the synchronous CLI.
    void set_producer(TraceProducer* producer) noexcept { producer_ = producer; }

    [[nodiscard]] std::span<const TraceEvent> events() const noexcept override {
        return {events_.data(), events_.size()};
    }
    void clear() noexcept override { events_.clear(); }

    [[nodiscard]] std::uint64_t total_emitted() const noexcept { return seq_; }

private:
    bool on_node(ggml_tensor* t, bool ask);
    void emit(ggml_tensor* t, std::uint64_t start_ns, std::uint64_t end_ns);

    std::uint32_t      session_id_;
    StringInternTable& names_;
    Options            opt_;

    SpanContext   token_ctx_{};
    std::uint32_t token_index_{0};
    TraceProducer* producer_{nullptr};

    std::uint64_t      seq_{0};
    std::uint64_t      pending_start_ns_{0};
    const ggml_tensor* pending_tensor_{nullptr};

    std::vector<TraceEvent> events_;
    std::vector<float>      scratch_;  // host staging for device tensors (bounded)
};

}  // namespace llmscope
