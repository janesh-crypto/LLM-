#pragma once
#include <cstdint>
#include <string_view>

namespace llmscope {

// Logical kind of a transformer node, derived from its ggml name by the grammar.
enum class LayerType : std::uint8_t {
    Embedding, Attention, MLP, Norm, OutputHead, Op, Unknown
};

enum class DeviceType : std::uint8_t { CPU, CUDA, Metal, Other };

// Subset of ggml tensor dtypes we name explicitly; everything else is Other.
enum class DType : std::uint8_t {
    F32, F16, BF16, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, Q8_K, Other
};

// Bitset of anomaly conditions. Stored as a plain uint32_t inside TraceEvent so
// the event stays trivially copyable (a std::bitset would not).
enum AnomalyFlags : std::uint32_t {
    Anomaly_None             = 0u,
    Anomaly_HasNaN           = 1u << 0,
    Anomaly_HasInf           = 1u << 1,
    Anomaly_Explosion        = 1u << 2,
    Anomaly_LatencySpike     = 1u << 3,  // reserved for Phase 2 (needs rolling mean)
    Anomaly_Saturation       = 1u << 4,
    Anomaly_AbnormalSparsity = 1u << 5,
};

[[nodiscard]] constexpr std::string_view to_string(LayerType t) noexcept {
    switch (t) {
        case LayerType::Embedding:  return "embedding";
        case LayerType::Attention:  return "attention";
        case LayerType::MLP:        return "mlp";
        case LayerType::Norm:       return "norm";
        case LayerType::OutputHead: return "output";
        case LayerType::Op:         return "op";
        case LayerType::Unknown:    return "unknown";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view to_string(DeviceType d) noexcept {
    switch (d) {
        case DeviceType::CPU:   return "cpu";
        case DeviceType::CUDA:  return "cuda";
        case DeviceType::Metal: return "metal";
        case DeviceType::Other: return "other";
    }
    return "other";
}

[[nodiscard]] constexpr std::string_view to_string(DType d) noexcept {
    switch (d) {
        case DType::F32:  return "f32";   case DType::F16:  return "f16";
        case DType::BF16: return "bf16";  case DType::Q2_K: return "q2_k";
        case DType::Q3_K: return "q3_k";  case DType::Q4_0: return "q4_0";
        case DType::Q4_1: return "q4_1";  case DType::Q4_K: return "q4_k";
        case DType::Q5_0: return "q5_0";  case DType::Q5_1: return "q5_1";
        case DType::Q5_K: return "q5_k";  case DType::Q6_K: return "q6_k";
        case DType::Q8_0: return "q8_0";  case DType::Q8_K: return "q8_k";
        case DType::Other:return "other";
    }
    return "other";
}

}  // namespace llmscope
