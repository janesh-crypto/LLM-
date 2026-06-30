#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llmscope {

// Maps node names to stable small integer ids. Names are a finite set per model,
// so this is populated once during warmup and is then effectively read-only.
//
// Threading: intern() is single-writer (called only from the instrumentation
// path). resolve() is safe concurrently with other resolve() calls and after the
// writer is quiescent. Phase 1 is fully synchronous, so no locking is needed.
class StringInternTable {
public:
    [[nodiscard]] std::uint32_t intern(std::string_view name) {
        std::string key(name);
        if (auto it = lookup_.find(key); it != lookup_.end()) return it->second;
        const auto id = static_cast<std::uint32_t>(names_.size());
        names_.push_back(key);
        lookup_.emplace(std::move(key), id);
        return id;
    }

    [[nodiscard]] std::string_view resolve(std::uint32_t id) const {
        return (id < names_.size()) ? std::string_view{names_[id]} : std::string_view{"<unknown>"};
    }

    [[nodiscard]] std::size_t size() const noexcept { return names_.size(); }

private:
    std::vector<std::string> names_;
    std::unordered_map<std::string, std::uint32_t> lookup_;
};

}  // namespace llmscope
