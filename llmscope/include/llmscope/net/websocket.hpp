#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmscope::ws {

// --- base64 (encode) --------------------------------------------------------
inline std::string base64(std::span<const std::uint8_t> in) {
    static constexpr char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 3 <= in.size(); i += 3) {
        const std::uint32_t n = (in[i] << 16) | (in[i + 1] << 8) | in[i + 2];
        out.push_back(tbl[(n >> 18) & 63]); out.push_back(tbl[(n >> 12) & 63]);
        out.push_back(tbl[(n >> 6) & 63]);  out.push_back(tbl[n & 63]);
    }
    if (const std::size_t rem = in.size() - i; rem == 1) {
        const std::uint32_t n = in[i] << 16;
        out.push_back(tbl[(n >> 18) & 63]); out.push_back(tbl[(n >> 12) & 63]);
        out.push_back('='); out.push_back('=');
    } else if (rem == 2) {
        const std::uint32_t n = (in[i] << 16) | (in[i + 1] << 8);
        out.push_back(tbl[(n >> 18) & 63]); out.push_back(tbl[(n >> 12) & 63]);
        out.push_back(tbl[(n >> 6) & 63]);  out.push_back('=');
    }
    return out;
}

// --- SHA-1 (FIPS 180) -------------------------------------------------------
inline std::array<std::uint8_t, 20> sha1(std::span<const std::uint8_t> msg) {
    auto rol = [](std::uint32_t v, int s) { return (v << s) | (v >> (32 - s)); };
    std::uint32_t h0 = 0x67452301, h1 = 0xEFCDAB89, h2 = 0x98BADCFE,
                  h3 = 0x10325476, h4 = 0xC3D2E1F0;
    std::vector<std::uint8_t> data(msg.begin(), msg.end());
    const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
    data.push_back(0x80);
    while (data.size() % 64 != 56) data.push_back(0x00);
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<std::uint8_t>((bits >> (i * 8)) & 0xFF));

    for (std::size_t chunk = 0; chunk < data.size(); chunk += 64) {
        std::uint32_t w[80];
        for (int i = 0; i < 16; ++i)
            w[i] = (data[chunk + i * 4] << 24) | (data[chunk + i * 4 + 1] << 16) |
                   (data[chunk + i * 4 + 2] << 8) | data[chunk + i * 4 + 3];
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        std::uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            std::uint32_t f, k;
            if (i < 20)      { f = (b & c) | (~b & d);          k = 0x5A827999; }
            else if (i < 40) { f = b ^ c ^ d;                    k = 0x6ED9EBA1; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d);  k = 0x8F1BBCDC; }
            else             { f = b ^ c ^ d;                    k = 0xCA62C1D6; }
            const std::uint32_t t = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = t;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    std::array<std::uint8_t, 20> out{};
    const std::uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j) out[i * 4 + j] = static_cast<std::uint8_t>((hs[i] >> (24 - j * 8)) & 0xFF);
    return out;
}

// --- RFC 6455 server handshake + framing ------------------------------------
inline std::string handshake_accept(std::string_view client_key) {
    std::string s(client_key);
    s += "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";   // the WebSocket GUID
    const auto digest = sha1({reinterpret_cast<const std::uint8_t*>(s.data()), s.size()});
    return base64(digest);
}

inline std::string build_handshake_response(std::string_view client_key) {
    return "HTTP/1.1 101 Switching Protocols\r\n"
           "Upgrade: websocket\r\n"
           "Connection: Upgrade\r\n"
           "Sec-WebSocket-Accept: " + handshake_accept(client_key) + "\r\n\r\n";
}

// Server -> client text frame (FIN, opcode 0x1, unmasked).
inline std::vector<std::uint8_t> encode_text_frame(std::string_view payload) {
    std::vector<std::uint8_t> f;
    f.push_back(0x81);
    const std::size_t n = payload.size();
    if (n < 126) {
        f.push_back(static_cast<std::uint8_t>(n));
    } else if (n <= 0xFFFF) {
        f.push_back(126);
        f.push_back(static_cast<std::uint8_t>((n >> 8) & 0xFF));
        f.push_back(static_cast<std::uint8_t>(n & 0xFF));
    } else {
        f.push_back(127);
        for (int i = 7; i >= 0; --i) f.push_back(static_cast<std::uint8_t>((n >> (i * 8)) & 0xFF));
    }
    f.insert(f.end(), payload.begin(), payload.end());
    return f;
}

// Extract the Sec-WebSocket-Key value from an HTTP upgrade request.
inline std::string parse_key(std::string_view request) {
    constexpr std::string_view h = "Sec-WebSocket-Key:";
    const auto pos = request.find(h);
    if (pos == std::string_view::npos) return {};
    auto s = request.substr(pos + h.size());
    const auto end = s.find("\r\n");
    s = s.substr(0, end == std::string_view::npos ? s.size() : end);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return std::string(s);
}

}  // namespace llmscope::ws
