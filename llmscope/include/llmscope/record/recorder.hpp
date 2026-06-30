#pragma once
#include "../adapters/adapter.hpp"
#include "../core/intern.hpp"
#include "../core/types.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace llmscope {

// Binary trace file (Phase 6 replay): a fixed header, the raw trivially-copyable
// TraceEvent array, then the intern table's names in id order. Because TraceEvent
// is a POD, the event section is a single block write/read; reading back interns
// the names in the same order so layer_id values stay valid.
#pragma pack(push, 1)
struct TraceFileHeader {
    char          magic[8];      // "LLMSCP1"
    std::uint32_t version;
    std::uint32_t reserved;
    std::uint64_t event_count;
    std::uint64_t name_count;
};
#pragma pack(pop)

inline bool write_trace(const std::string& path, std::span<const TraceEvent> events,
                        const StringInternTable& names) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    TraceFileHeader h{};
    std::memcpy(h.magic, "LLMSCP1", 8);
    h.version = 1;
    h.event_count = events.size();
    h.name_count  = names.size();
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (!events.empty())
        f.write(reinterpret_cast<const char*>(events.data()),
                static_cast<std::streamsize>(events.size() * sizeof(TraceEvent)));
    for (std::uint32_t i = 0; i < names.size(); ++i) {
        const std::string_view s = names.resolve(i);
        const std::uint32_t len = static_cast<std::uint32_t>(s.size());
        f.write(reinterpret_cast<const char*>(&len), sizeof(len));
        f.write(s.data(), static_cast<std::streamsize>(len));
    }
    return static_cast<bool>(f);
}

inline bool read_trace(const std::string& path, std::vector<TraceEvent>& events,
                       StringInternTable& names) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    TraceFileHeader h{};
    f.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!f || std::memcmp(h.magic, "LLMSCP1", 8) != 0) return false;

    events.resize(h.event_count);
    if (h.event_count)
        f.read(reinterpret_cast<char*>(events.data()),
               static_cast<std::streamsize>(h.event_count * sizeof(TraceEvent)));
    for (std::uint64_t i = 0; i < h.name_count; ++i) {
        std::uint32_t len = 0;
        f.read(reinterpret_cast<char*>(&len), sizeof(len));
        std::string s(len, '\0');
        if (len) f.read(s.data(), len);
        (void)names.intern(s);  // re-assigns the same ids in order
    }
    return static_cast<bool>(f) || f.eof();
}

// Sink that records the whole session and writes it on finalize() for later replay.
class RecorderSink : public Sink {
public:
    RecorderSink(std::string path, const StringInternTable& names)
        : path_(std::move(path)), names_(names) {}
    void consume(const TokenRecord&, std::span<const TraceEvent> events) override {
        buf_.insert(buf_.end(), events.begin(), events.end());
    }
    void finalize() override { (void)write_trace(path_, buf_, names_); }
    [[nodiscard]] std::size_t size() const noexcept { return buf_.size(); }

private:
    std::string              path_;
    const StringInternTable& names_;
    std::vector<TraceEvent>  buf_;
};

}  // namespace llmscope
