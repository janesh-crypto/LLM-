#include "llmscope/adapters/llama_adapter.hpp"

#include "llmscope/adapters/name_grammar.hpp"
#include "llmscope/core/clock.hpp"

// ggml is included here, in the .cpp, so the dependency stays contained.
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <string_view>

namespace llmscope {
namespace {

DType map_dtype(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return DType::F32;
        case GGML_TYPE_F16:  return DType::F16;
        case GGML_TYPE_BF16: return DType::BF16;
        case GGML_TYPE_Q2_K: return DType::Q2_K;
        case GGML_TYPE_Q3_K: return DType::Q3_K;
        case GGML_TYPE_Q4_0: return DType::Q4_0;
        case GGML_TYPE_Q4_1: return DType::Q4_1;
        case GGML_TYPE_Q4_K: return DType::Q4_K;
        case GGML_TYPE_Q5_0: return DType::Q5_0;
        case GGML_TYPE_Q5_1: return DType::Q5_1;
        case GGML_TYPE_Q5_K: return DType::Q5_K;
        case GGML_TYPE_Q6_K: return DType::Q6_K;
        case GGML_TYPE_Q8_0: return DType::Q8_0;
        case GGML_TYPE_Q8_K: return DType::Q8_K;
        default:             return DType::Other;
    }
}

TensorShape shape_of(const ggml_tensor* t) {
    TensorShape s;
    std::uint8_t rank = 1;
    for (int i = 0; i < 4; ++i) {
        s.dims[i] = static_cast<std::int64_t>(t->ne[i]);
        if (t->ne[i] > 1) rank = static_cast<std::uint8_t>(i + 1);
    }
    s.rank  = rank;
    s.dtype = map_dtype(t->type);
    return s;
}

}  // namespace

LlamaCppAdapter::LlamaCppAdapter(std::uint32_t session_id, StringInternTable& names)
    : LlamaCppAdapter(session_id, names, Options{}) {}

LlamaCppAdapter::LlamaCppAdapter(std::uint32_t session_id, StringInternTable& names, Options opt)
    : session_id_(session_id), names_(names), opt_(opt) {
    events_.reserve(4096);
    if (opt_.capture_stats)
        scratch_.reserve(static_cast<std::size_t>(
            std::min<std::int64_t>(opt_.max_capture_elems, 1 << 20)));
}

void LlamaCppAdapter::begin_token(const SpanContext& token_ctx, std::uint32_t token_index) noexcept {
    token_ctx_   = token_ctx;
    token_index_ = token_index;
}

bool LlamaCppAdapter::eval_callback(ggml_tensor* t, bool ask, void* user_data) {
    return static_cast<LlamaCppAdapter*>(user_data)->on_node(t, ask);
}

bool LlamaCppAdapter::on_node(ggml_tensor* t, bool ask) {
    if (ask) {
        // Pre-compute hook: record the start time and request the post-compute
        // callback by returning true. The scheduler invokes ask=true then, after
        // the node is computed, ask=false for the same tensor, strictly serially.
        pending_start_ns_ = now_ns();
        pending_tensor_   = t;
        return true;
    }
    const std::uint64_t end   = now_ns();
    const std::uint64_t start = (pending_tensor_ == t) ? pending_start_ns_ : end;
    emit(t, start, end);
    return true;  // continue graph execution
}

void LlamaCppAdapter::emit(ggml_tensor* t, std::uint64_t start_ns, std::uint64_t end_ns) {
    TraceEvent e;
    e.seq         = seq_++;
    e.ctx         = token_ctx_;     // parent token span (Tier-1)
    e.session_id  = session_id_;
    e.token_index = token_index_;
    e.start_ns    = start_ns;
    e.end_ns      = end_ns;

    const std::string_view name(t->name);
    e.layer_id    = names_.intern(name);
    const ParsedName pn = parse_node_name(name);
    e.type        = pn.type;
    e.layer_index = pn.layer_index;

    e.out_shape = shape_of(t);
    if (t->src[0]) e.in_shape = shape_of(t->src[0]);

    const bool is_host = (t->buffer != nullptr) && ggml_backend_buffer_is_host(t->buffer);
    e.device = is_host ? DeviceType::CPU
                       : (opt_.default_device == DeviceType::CPU ? DeviceType::CUDA
                                                                 : opt_.default_device);

    // Activation statistics: only for F32, contiguous, materialized tensors, and
    // only up to max_capture_elems so one huge tensor cannot blow the budget. This
    // is the on-demand "full copy only when needed" path from the design; in
    // Phase 1 we always sample (capped) to exercise it.
    if (opt_.capture_stats && t->type == GGML_TYPE_F32 && t->data != nullptr &&
        ggml_is_contiguous(t)) {
        const std::int64_t n = ggml_nelements(t);
        const std::int64_t m = std::min(n, opt_.max_capture_elems);
        if (m > 0) {
            const float* src = nullptr;
            if (is_host) {
                src = static_cast<const float*>(t->data);
            } else {
                scratch_.resize(static_cast<std::size_t>(m));
                ggml_backend_tensor_get(t, scratch_.data(), 0,
                                        static_cast<std::size_t>(m) * sizeof(float));
                src = scratch_.data();
            }
            const StatResult r = compute_stats({src, static_cast<std::size_t>(m)}, opt_.thresholds);
            e.stats   = r.stats;
            e.anomaly = r.flags;
        }
    }

    // Streaming mode: hand off non-blocking and return immediately. Buffered mode:
    // accumulate for the synchronous sink. The hot path never allocates or blocks.
    if (producer_) {
        (void)producer_->try_push(e);  // drop-on-full is intentional; counted by the queue
    } else {
        events_.push_back(e);
    }
}

}  // namespace llmscope
