#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llmscope {

// A quantized 2D field for terminal/graphical heatmap rendering. levels are
// row-major, each in [0, nlevels). Pure and rendering-agnostic.
struct Heatmap {
    int rows{0}, cols{0}, nlevels{0};
    float vmin{0}, vmax{0};
    std::vector<std::uint8_t> levels;
    [[nodiscard]] std::uint8_t at(int r, int c) const {
        return levels[static_cast<std::size_t>(r) * cols + c];
    }
};

// Quantize row-major data[rows*cols] into nlevels buckets by min-max scaling.
// Non-finite entries map to level 0. A flat field (max==min) maps to all zeros.
[[nodiscard]] inline Heatmap quantize_heatmap(std::span<const float> data, int rows, int cols,
                                              int nlevels = 8) {
    Heatmap h;
    if (rows <= 0 || cols <= 0 || nlevels < 2) return h;
    const std::size_t need = static_cast<std::size_t>(rows) * cols;
    if (data.size() < need) return h;

    h.rows = rows; h.cols = cols; h.nlevels = nlevels;
    h.levels.resize(need);

    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < need; ++i)
        if (std::isfinite(data[i])) { mn = std::min(mn, data[i]); mx = std::max(mx, data[i]); }

    if (!(mx > mn)) {
        h.vmin = (mn == std::numeric_limits<float>::infinity()) ? 0.0f : mn;
        h.vmax = (mx == -std::numeric_limits<float>::infinity()) ? 0.0f : mx;
        return h;  // levels already all-zero
    }
    h.vmin = mn; h.vmax = mx;
    const float inv = static_cast<float>(nlevels - 1) / (mx - mn);
    for (std::size_t i = 0; i < need; ++i) {
        const float v = data[i];
        if (!std::isfinite(v)) { h.levels[i] = 0; continue; }
        const int lv = static_cast<int>(std::lround((v - mn) * inv));
        h.levels[i] = static_cast<std::uint8_t>(std::clamp(lv, 0, nlevels - 1));
    }
    return h;
}

// Average-pool a (sr x sc) row-major field down to (dr x dc). Used to fit a large
// attention matrix into a display grid before quantizing.
[[nodiscard]] inline std::vector<float> downsample(std::span<const float> src, int sr, int sc,
                                                   int dr, int dc) {
    std::vector<float> out(static_cast<std::size_t>(dr) * dc, 0.0f);
    if (sr <= 0 || sc <= 0 || dr <= 0 || dc <= 0) return out;
    if (src.size() < static_cast<std::size_t>(sr) * sc) return out;
    for (int r = 0; r < dr; ++r) {
        const int r0 = static_cast<int>(static_cast<long long>(r) * sr / dr);
        const int r1 = std::max(r0 + 1, static_cast<int>(static_cast<long long>(r + 1) * sr / dr));
        for (int c = 0; c < dc; ++c) {
            const int c0 = static_cast<int>(static_cast<long long>(c) * sc / dc);
            const int c1 = std::max(c0 + 1, static_cast<int>(static_cast<long long>(c + 1) * sc / dc));
            double acc = 0.0; int cnt = 0;
            for (int i = r0; i < r1 && i < sr; ++i)
                for (int j = c0; j < c1 && j < sc; ++j) { acc += src[static_cast<std::size_t>(i) * sc + j]; ++cnt; }
            out[static_cast<std::size_t>(r) * dc + c] = cnt ? static_cast<float>(acc / cnt) : 0.0f;
        }
    }
    return out;
}

}  // namespace llmscope
