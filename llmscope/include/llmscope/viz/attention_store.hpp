#pragma once
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace llmscope {

// Latest attention matrix per transformer block. The adapter captures the
// kq_soft_max output on demand (off the hottest path), downsamples it to a bounded
// grid, and stores it here; the heatmap pane reads it. Small and mutex-guarded
// because attention capture is per-layer-per-token, not per-node.
struct AttentionMatrix {
    int rows{0}, cols{0};
    std::uint32_t token{0};
    std::vector<float> data;  // row-major rows*cols
};

class AttentionStore {
public:
    void put(int layer, int rows, int cols, std::span<const float> d, std::uint32_t token) {
        std::lock_guard<std::mutex> lk(m_);
        auto& a = latest_[layer];
        a.rows = rows; a.cols = cols; a.token = token;
        a.data.assign(d.begin(), d.end());
    }
    [[nodiscard]] bool get(int layer, AttentionMatrix& out) const {
        std::lock_guard<std::mutex> lk(m_);
        auto it = latest_.find(layer);
        if (it == latest_.end()) return false;
        out = it->second;
        return true;
    }
    [[nodiscard]] std::vector<int> layers() const {
        std::lock_guard<std::mutex> lk(m_);
        std::vector<int> v; v.reserve(latest_.size());
        for (const auto& [k, _] : latest_) v.push_back(k);
        return v;
    }

private:
    mutable std::mutex m_;
    std::unordered_map<int, AttentionMatrix> latest_;
};

}  // namespace llmscope
