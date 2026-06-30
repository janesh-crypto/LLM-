#pragma once
#include "../core/enums.hpp"
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>

namespace llmscope {

struct ParsedName {
    LayerType    type{LayerType::Unknown};
    std::int32_t layer_index{-1};
};

namespace detail {
[[nodiscard]] inline bool contains(std::string_view hay, std::string_view needle) noexcept {
    return hay.find(needle) != std::string_view::npos;
}
}  // namespace detail

// Translates a ggml node name into a logical layer type + transformer block
// index. llama.cpp names nodes deterministically, e.g. "attn_norm-0",
// "ffn_up-12", "kq_soft_max-3", "result_output", "inp_embd". The trailing
// "-<int>" encodes the block index; global nodes have none.
//
// Heuristic and table-like by design: llama.cpp naming evolves across versions,
// so this one function is the single place to extend when new names appear. The
// ordering of the checks is significant (see inline note on norm vs ffn/attn).
[[nodiscard]] inline ParsedName parse_node_name(std::string_view name) {
    ParsedName p;

    // Split a trailing "-<digits>" suffix into the block index.
    std::string_view prefix = name;
    if (const auto dash = name.rfind('-'); dash != std::string_view::npos && dash + 1 < name.size()) {
        const std::string_view suffix = name.substr(dash + 1);
        bool all_digits = !suffix.empty();
        for (const char c : suffix) all_digits &= (std::isdigit(static_cast<unsigned char>(c)) != 0);
        if (all_digits) {
            p.layer_index = 0;
            for (const char c : suffix) p.layer_index = p.layer_index * 10 + (c - '0');
            prefix = name.substr(0, dash);
        }
    }

    // Case-insensitive prefix matching (llama uses "Qcur", "Kcur", ...).
    std::string lc(prefix);
    for (char& c : lc) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    using detail::contains;

    // Order matters: classify norms BEFORE ffn/attn so "attn_norm" and "ffn_norm"
    // both resolve to Norm (they are normalization ops that happen to sit inside
    // those blocks). Output head is checked before the broad attention bucket.
    if (contains(lc, "embd") || contains(lc, "embed") || contains(lc, "inp_tokens") ||
        contains(lc, "token_embd")) {
        p.type = LayerType::Embedding;
    } else if (contains(lc, "norm") || contains(lc, "rms")) {
        p.type = LayerType::Norm;
    } else if (contains(lc, "ffn") || contains(lc, "mlp") || contains(lc, "gate") ||
               contains(lc, "_up") || contains(lc, "_down")) {
        p.type = LayerType::MLP;
    } else if (contains(lc, "result_output") || lc == "output" || contains(lc, "logits")) {
        p.type = LayerType::OutputHead;
    } else if (contains(lc, "attn") || contains(lc, "kq") || contains(lc, "rope") ||
               contains(lc, "cache") || contains(lc, "qcur") || contains(lc, "kcur") ||
               contains(lc, "vcur") || lc == "q" || lc == "k" || lc == "v" ||
               lc == "wo" || lc == "wqkv") {
        p.type = LayerType::Attention;
    } else {
        p.type = LayerType::Op;
    }
    return p;
}

}  // namespace llmscope
