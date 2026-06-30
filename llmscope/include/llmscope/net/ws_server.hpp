#pragma once
#include "websocket.hpp"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace llmscope::ws {

// Minimal RFC 6455 server: accepts connections, performs the upgrade handshake,
// and broadcasts text frames to all connected clients (e.g. JSON trace snapshots).
// One acceptor thread; broadcasts come from the caller's thread. Read-side framing
// from clients is not needed for a push-only telemetry feed.
class WebSocketServer {
public:
    ~WebSocketServer() { stop(); }

    bool start(std::uint16_t port) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(port);
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) { close_fd(listen_fd_); listen_fd_ = -1; return false; }
        socklen_t alen = sizeof(addr);
        ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen);
        port_ = ntohs(addr.sin_port);
        if (::listen(listen_fd_, 16) < 0) { close_fd(listen_fd_); listen_fd_ = -1; return false; }
        running_.store(true);
        acceptor_ = std::thread([this] { accept_loop(); });
        return true;
    }

    [[nodiscard]] std::uint16_t port() const noexcept { return port_; }

    void broadcast(std::string_view text) {
        const auto frame = encode_text_frame(text);
        std::lock_guard<std::mutex> lk(clients_m_);
        for (auto it = clients_.begin(); it != clients_.end();) {
            const ssize_t w = ::send(*it, frame.data(), frame.size(), MSG_NOSIGNAL);
            if (w < 0) { close_fd(*it); it = clients_.erase(it); } else ++it;
        }
    }

    void stop() {
        bool was = running_.exchange(false);
        if (!was) return;
        if (listen_fd_ >= 0) { ::shutdown(listen_fd_, SHUT_RDWR); close_fd(listen_fd_); listen_fd_ = -1; }
        if (acceptor_.joinable()) acceptor_.join();
        std::lock_guard<std::mutex> lk(clients_m_);
        for (int fd : clients_) close_fd(fd);
        clients_.clear();
    }

private:
    static void close_fd(int fd) { if (fd >= 0) ::close(fd); }

    void accept_loop() {
        while (running_.load()) {
            const int fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd < 0) { if (!running_.load()) break; continue; }
            std::string req;
            char buf[2048];
            while (req.find("\r\n\r\n") == std::string::npos) {
                const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
                if (r <= 0) break;
                req.append(buf, static_cast<std::size_t>(r));
                if (req.size() > (1 << 16)) break;
            }
            const std::string key = parse_key(req);
            if (key.empty()) { close_fd(fd); continue; }
            const std::string resp = build_handshake_response(key);
            // Register before replying so a client that has read the response is
            // guaranteed to be in the broadcast set.
            { std::lock_guard<std::mutex> lk(clients_m_); clients_.push_back(fd); }
            ::send(fd, resp.data(), resp.size(), MSG_NOSIGNAL);
        }
    }

    int                 listen_fd_{-1};
    std::uint16_t       port_{0};
    std::atomic<bool>   running_{false};
    std::thread         acceptor_;
    std::mutex          clients_m_;
    std::vector<int>    clients_;
};

}  // namespace llmscope::ws
#endif  // unix/apple
