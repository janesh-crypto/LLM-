#pragma once
#include "../core/enums.hpp"
#include "../core/types.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace llmscope {

struct StatThresholds {
    float zero_eps      = 1.0e-6f;  // |x| <= eps counts toward sparsity
    float explosion_abs = 1.0e4f;   // |x| > this flags an exploding activation
};

struct StatResult {
    ActivationStats stats{};
    std::uint32_t   flags{Anomaly_None};
};

// Single-pass reduction over a float buffer. Written to autovectorize: a flat
// loop with simple accumulators and no early exits. Non-finite values are counted
// but excluded from min/max/sum so one NaN does not poison every statistic.
//
// Tradeoff: single-pass sum/sumsq variance is marginally less numerically stable
// than two-pass Welford, but for activation diagnostics the precision is ample and
// it costs one pass instead of two. This is the hottest leaf in the system, so it
// is the prime candidate for the Phase 7 benchmark and an xsimd rewrite.
[[nodiscard]] inline StatResult compute_stats(std::span<const float> x,
                                              const StatThresholds& thr = {}) noexcept {
    StatResult out;
    if (x.empty()) return out;

    double sum = 0.0, sumsq = 0.0;
    float  mn = std::numeric_limits<float>::infinity();
    float  mx = -std::numeric_limits<float>::infinity();
    std::int64_t finite = 0, small = 0, nan_n = 0, inf_n = 0;

    for (const float v : x) {
        if (std::isnan(v)) { ++nan_n; continue; }
        if (std::isinf(v)) { ++inf_n; continue; }
        ++finite;
        sum   += v;
        sumsq += static_cast<double>(v) * v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (std::fabs(v) <= thr.zero_eps) ++small;
    }

    if (nan_n) out.flags |= Anomaly_HasNaN;
    if (inf_n) out.flags |= Anomaly_HasInf;

    if (finite == 0) {
        out.stats.valid = true;  // we did inspect it; it is simply all non-finite
        return out;
    }

    const double mean = sum / static_cast<double>(finite);
    const double var  = std::max(0.0, sumsq / static_cast<double>(finite) - mean * mean);

    out.stats.mean     = static_cast<float>(mean);
    out.stats.stddev   = static_cast<float>(std::sqrt(var));
    out.stats.min      = mn;
    out.stats.max      = mx;
    out.stats.sparsity = static_cast<float>(small) / static_cast<float>(finite);
    out.stats.valid    = true;

    if (std::fabs(mx) > thr.explosion_abs || std::fabs(mn) > thr.explosion_abs)
        out.flags |= Anomaly_Explosion;

    return out;
}

}  // namespace llmscope
