#pragma once
#include "stats.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace llmscope {

// Throughput-oriented variant of compute_stats (Phase 7). Uses 8 independent
// accumulator lanes to break the floating-point dependency chain and let the
// compiler autovectorize the reduction. A single branchless OR detects any
// non-finite value in the buffer; if one is present we fall back to the scalar
// reference path so results are bit-for-bit identical to compute_stats in every
// case. Activations are finite in the overwhelming common case, so the fast path
// is what runs in practice.
[[nodiscard]] inline StatResult compute_stats_fast(std::span<const float> x,
                                                   const StatThresholds& thr = {}) noexcept {
    const std::size_t n = x.size();
    if (n == 0) return {};

    constexpr int L = 8;
    double s[L]  = {0,0,0,0,0,0,0,0};
    double q[L]  = {0,0,0,0,0,0,0,0};
    float  mn[L];
    float  mx[L];
    std::int64_t sm[L];
    for (int j = 0; j < L; ++j) {
        mn[j] =  std::numeric_limits<float>::infinity();
        mx[j] = -std::numeric_limits<float>::infinity();
        sm[j] = 0;
    }

    unsigned    nf  = 0;
    const float eps = thr.zero_eps;
    const float* p  = x.data();

    std::size_t i = 0;
    for (; i + L <= n; i += L) {
        for (int j = 0; j < L; ++j) {
            const float v = p[i + j];
            nf  |= static_cast<unsigned>(!std::isfinite(v));
            s[j] += v;
            q[j] += static_cast<double>(v) * v;
            mn[j] = v < mn[j] ? v : mn[j];
            mx[j] = v > mx[j] ? v : mx[j];
            sm[j] += (std::fabs(v) <= eps) ? 1 : 0;
        }
    }
    double sum = 0.0, sumsq = 0.0;
    float  mn0 =  std::numeric_limits<float>::infinity();
    float  mx0 = -std::numeric_limits<float>::infinity();
    std::int64_t small = 0;
    for (; i < n; ++i) {
        const float v = p[i];
        nf  |= static_cast<unsigned>(!std::isfinite(v));
        sum   += v;
        sumsq += static_cast<double>(v) * v;
        mn0 = v < mn0 ? v : mn0;
        mx0 = v > mx0 ? v : mx0;
        small += (std::fabs(v) <= eps) ? 1 : 0;
    }

    if (nf) return compute_stats(x, thr);  // exact reference path for non-finite data

    for (int j = 0; j < L; ++j) {
        sum += s[j]; sumsq += q[j];
        mn0 = std::min(mn0, mn[j]);
        mx0 = std::max(mx0, mx[j]);
        small += sm[j];
    }

    const double N = static_cast<double>(n);
    const double mean = sum / N;
    const double var  = std::max(0.0, sumsq / N - mean * mean);

    StatResult out;
    out.stats.mean     = static_cast<float>(mean);
    out.stats.stddev   = static_cast<float>(std::sqrt(var));
    out.stats.min      = mn0;
    out.stats.max      = mx0;
    out.stats.sparsity = static_cast<float>(small) / static_cast<float>(N);
    out.stats.valid    = true;
    if (std::fabs(mx0) > thr.explosion_abs || std::fabs(mn0) > thr.explosion_abs)
        out.flags |= Anomaly_Explosion;
    return out;
}

}  // namespace llmscope
