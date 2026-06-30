// llmscope-tui : live terminal UI (Phases 4 + 5).
//
// Three views over the live trace, switchable with keys 1/2/3 (or Tab):
//   1 Dashboard  - per-layer-type latency, slowest blocks, anomaly feed
//   2 Flamegraph - aggregated op flame graph (root -> layer type -> node)
//   3 Attention  - heatmap of the latest kq_soft_max matrix for a block
//
// All views read the multi-reader history ring / attention store that the
// background aggregator + adapter fill. To run without a GGUF model this binary
// drives the pipeline with a synthetic source; wiring a real model is a one-liner
// (LlamaCppAdapter::set_producer(&queue) + AttentionStore capture).
//
// --snapshot renders one frame of the selected --view to stdout (no terminal).
// --ws PORT also streams JSON trace snapshots over WebSocket.
#include "llmscope/core/clock.hpp"
#include "llmscope/core/intern.hpp"
#include "llmscope/core/trace_context.hpp"
#include "llmscope/export/json_export.hpp"
#include "llmscope/pipeline/aggregator.hpp"
#include "llmscope/ui/dashboard_model.hpp"
#include "llmscope/viz/attention_store.hpp"
#include "llmscope/viz/flamegraph.hpp"
#include "llmscope/viz/heatmap.hpp"
#include "llmscope/net/ws_server.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace llmscope;
using namespace ftxui;

namespace {

struct NodeSpec { const char* fmt; LayerType type; double base_ms; };
const NodeSpec kNodes[] = {
    {"attn_norm-%d",   LayerType::Norm,      0.05}, {"Qcur-%d",     LayerType::Attention, 0.30},
    {"Kcur-%d",        LayerType::Attention, 0.30}, {"Vcur-%d",     LayerType::Attention, 0.30},
    {"kq_soft_max-%d", LayerType::Attention, 0.45}, {"kqv_out-%d",  LayerType::Attention, 0.40},
    {"ffn_norm-%d",    LayerType::Norm,      0.05}, {"ffn_gate-%d", LayerType::MLP,       0.60},
    {"ffn_up-%d",      LayerType::MLP,       0.60}, {"ffn_down-%d", LayerType::MLP,       0.65},
};

std::string fmt(const char* f, double v) { char b[64]; std::snprintf(b, sizeof(b), f, v); return b; }

// Build a synthetic causal attention matrix (lower-triangular, recency-weighted)
// so the heatmap view has realistic structure without a model.
std::vector<float> synth_attention(int n, std::mt19937_64& rng) {
    std::vector<float> m(static_cast<std::size_t>(n) * n, 0.0f);
    std::uniform_real_distribution<float> noise(0.0f, 0.25f);
    for (int q = 0; q < n; ++q) {
        float sum = 0.0f;
        for (int k = 0; k <= q; ++k) {
            const float recency = 1.0f - static_cast<float>(q - k) / static_cast<float>(n);
            const float w = recency * recency + noise(rng) + (k == 0 ? 0.6f : 0.0f);  // sink token
            m[static_cast<std::size_t>(q) * n + k] = w; sum += w;
        }
        if (sum > 0) for (int k = 0; k <= q; ++k) m[static_cast<std::size_t>(q) * n + k] /= sum;
    }
    return m;
}

void synth_loop(std::stop_token st, TraceProducer& out, AttentionStore& attn, int layers,
                const std::atomic<bool>& paused, StringInternTable& names,
                int force_spike_token = -1, int force_nan_token = -1) {
    TraceContextManager tctx;
    std::mt19937_64 rng(0xC0FFEE);
    std::normal_distribution<double> jitter(1.0, 0.06);
    std::uniform_int_distribution<int> spike_roll(0, 150), nan_roll(0, 200), blk(0, layers - 1);
    std::uint64_t seq = 0; std::uint32_t tok = 0;
    const SpanContext request = tctx.start_request();

    while (!st.stop_requested()) {
        if (paused.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20)); continue;
        }
        const SpanContext tspan = tctx.start_child(request);
        int spike_block = (spike_roll(rng) == 0) ? blk(rng) : -1;
        int nan_block   = (nan_roll(rng) == 0)   ? blk(rng) : -1;
        if (force_spike_token >= 0 && static_cast<int>(tok) == force_spike_token) spike_block = layers / 2;
        if (force_nan_token   >= 0 && static_cast<int>(tok) == force_nan_token)   nan_block   = layers / 3;

        auto emit = [&](const std::string& name, LayerType type, int block, double ms, std::uint32_t an) {
            TraceEvent e;
            e.seq = seq++; e.ctx = tctx.start_child(tspan); e.token_index = tok;
            e.layer_id = names.intern(name); e.type = type; e.layer_index = block; e.device = DeviceType::CPU;
            const std::uint64_t start = now_ns();
            e.start_ns = start; e.end_ns = start + static_cast<std::uint64_t>(ms * 1.0e6);
            e.out_shape.dims = {4096, 1, 1, 1}; e.out_shape.rank = 1; e.out_shape.dtype = DType::F32;
            e.stats = {0.02f, 0.45f, -3.0f, 3.0f, 0.08f, true}; e.anomaly = an;
            (void)out.try_push(e);
        };
        emit("inp_embd", LayerType::Embedding, -1, 0.04 * jitter(rng), 0);
        for (int l = 0; l < layers; ++l) {
            char buf[64];
            for (const auto& n : kNodes) {
                std::snprintf(buf, sizeof(buf), n.fmt, l);
                double ms = n.base_ms * jitter(rng); std::uint32_t an = 0;
                if (l == spike_block && n.type == LayerType::MLP) ms *= 40.0;
                if (l == nan_block && n.type == LayerType::Attention) an |= Anomaly_HasNaN;
                emit(buf, n.type, l, ms, an);
            }
            // Capture an attention matrix for a couple of representative blocks.
            if (l == layers / 2 || l == layers / 4) {
                const int n = 40;
                const auto mat = synth_attention(n, rng);
                attn.put(l, n, n, mat, tok);
            }
        }
        emit("result_norm",   LayerType::Norm,       -1, 0.05 * jitter(rng), 0);
        emit("result_output", LayerType::OutputHead, -1, 0.35 * jitter(rng), 0);
        ++tok;
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
}

Color type_color(LayerType t) {
    switch (t) {
        case LayerType::Attention:  return Color::CyanLight;
        case LayerType::MLP:        return Color::GreenLight;
        case LayerType::Norm:       return Color::GrayLight;
        case LayerType::Embedding:  return Color::BlueLight;
        case LayerType::OutputHead: return Color::MagentaLight;
        default:                    return Color::GrayDark;
    }
}

std::string fit(std::string s, int w) {
    if (static_cast<int>(s.size()) > w) s = s.substr(0, std::max(0, w));
    s.append(std::max(0, w - static_cast<int>(s.size())), ' ');
    return s;
}

// ---------- Dashboard view ----------
Element render_anomaly(const AnomalyRow& a, const StringInternTable& names) {
    std::string flags;
    if (a.flags & Anomaly_HasNaN)       flags += "NaN ";
    if (a.flags & Anomaly_HasInf)       flags += "Inf ";
    if (a.flags & Anomaly_Explosion)    flags += "EXPLODE ";
    if (a.flags & Anomaly_LatencySpike) flags += "SPIKE ";
    const Color c = (a.flags & (Anomaly_HasNaN | Anomaly_HasInf | Anomaly_Explosion))
                        ? Color::RedLight : Color::YellowLight;
    return hbox({ text(fmt("%6.0f", static_cast<double>(a.token))) | size(WIDTH, EQUAL, 6), text(" "),
                  text(std::string(names.resolve(a.layer_id))) | size(WIDTH, EQUAL, 16),
                  text(fmt("%7.2f ms ", a.latency_ms)) | size(WIDTH, EQUAL, 11),
                  text(flags) | bold }) | color(c);
}

Element render_dashboard(const DashboardModel& m, const StringInternTable& names) {
    Elements type_rows{ hbox({ text("type") | size(WIDTH, EQUAL, 11) | dim,
        text("count") | size(WIDTH, EQUAL, 10) | dim, text("total ms") | size(WIDTH, EQUAL, 12) | dim,
        text("avg us") | size(WIDTH, EQUAL, 10) | dim }) };
    for (const auto& r : m.by_type)
        type_rows.push_back(hbox({
            text(std::string(to_string(r.type))) | size(WIDTH, EQUAL, 11) | color(type_color(r.type)),
            text(fmt("%.0f", static_cast<double>(r.count))) | size(WIDTH, EQUAL, 10),
            text(fmt("%.2f", r.total_ms)) | size(WIDTH, EQUAL, 12),
            text(fmt("%.1f", r.avg_ms * 1000.0)) | size(WIDTH, EQUAL, 10) }));

    Elements block_rows;
    for (const auto& b : m.top_blocks) {
        const float frac = (m.max_block_ms > 0.0) ? static_cast<float>(b.total_ms / m.max_block_ms) : 0.0f;
        block_rows.push_back(hbox({ text(fmt("blk %2.0f", static_cast<double>(b.block))) | size(WIDTH, EQUAL, 7),
            gauge(frac) | flex | color(Color::GreenLight),
            text(fmt(" %7.2f ms", b.total_ms)) | size(WIDTH, EQUAL, 12) }));
    }
    if (block_rows.empty()) block_rows.push_back(text("(waiting for data)") | dim);

    Elements anomaly_rows{ hbox({ text("token") | size(WIDTH, EQUAL, 6) | dim, text(" "),
        text("node") | size(WIDTH, EQUAL, 16) | dim, text("latency") | size(WIDTH, EQUAL, 11) | dim,
        text("flags") | dim }) };
    for (const auto& a : m.recent_anomalies) anomaly_rows.push_back(render_anomaly(a, names));
    if (m.recent_anomalies.empty()) anomaly_rows.push_back(text("none detected") | dim | color(Color::GreenLight));

    return vbox({
        hbox({ window(text(" latency by layer type "), vbox(std::move(type_rows))) | flex,
               window(text(" slowest blocks "), vbox(std::move(block_rows))) | flex }),
        window(text(" anomaly feed "), vbox(std::move(anomaly_rows))) | flex });
}

// ---------- Flamegraph view ----------
Element render_flamegraph(const FlameGraph& fg, const StringInternTable& names, int width = 96) {
    auto level = [&](int depth) {
        Elements cells;
        for (const auto& f : fg.frames) {
            if (f.depth != depth) continue;
            const int chars = std::max(1, static_cast<int>(std::lround(f.w * width)));
            std::string label = f.root ? "all compute"
                              : (depth == 1 ? std::string(to_string(f.type))
                                            : std::string(names.resolve(f.layer_id)));
            label = " " + label;
            const Color bg = f.root ? Color::SteelBlue : type_color(f.type);
            cells.push_back(text(fit(label, chars)) | size(WIDTH, EQUAL, chars)
                            | bgcolor(bg) | color(Color::Black));
        }
        return hbox(std::move(cells));
    };
    return window(text(fmt(" op flame graph  (total %.2f ms) ", fg.total_ms)),
                  vbox({ level(0), level(1), level(2),
                         text(""), text("width is proportional to cumulative time; "
                                        "root -> layer type -> node") | dim }));
}

// ---------- Attention view ----------
Color heat_color(int level, int nlevels) {
    const float f = (nlevels > 1) ? static_cast<float>(level) / (nlevels - 1) : 0.0f;
    // blue (low) -> cyan -> green -> yellow -> red (high)
    int r, g, b;
    if (f < 0.5f) { const float t = f / 0.5f; r = 0; g = static_cast<int>(255 * t); b = static_cast<int>(255 * (1 - t)); }
    else          { const float t = (f - 0.5f) / 0.5f; r = static_cast<int>(255 * t); g = 255 - static_cast<int>(120 * t); b = 0; }
    return Color::RGB(static_cast<std::uint8_t>(r), static_cast<std::uint8_t>(g), static_cast<std::uint8_t>(b));
}

Element render_attention(const AttentionStore& store, int layer, int cols = 40, int rows = 18) {
    AttentionMatrix m;
    if (!store.get(layer, m) || m.rows == 0)
        return window(text(" attention "), text("(waiting for attention capture)") | dim);
    const auto ds = downsample(m.data, m.rows, m.cols, rows, cols);
    const auto h = quantize_heatmap(ds, rows, cols, 12);
    static const char ramp[] = " .:-=+*oO#%@";  // 12 levels, dark -> dense
    Elements grid;
    for (int r = 0; r < h.rows; ++r) {
        Elements row;
        for (int c = 0; c < h.cols; ++c) {
            const int lv = h.at(r, c);
            row.push_back(text(std::string(1, ramp[lv])) | color(heat_color(lv, h.nlevels)));
        }
        grid.push_back(hbox(std::move(row)));
    }
    Elements legend;
    for (int l = 0; l < 12; ++l)
        legend.push_back(text(std::string(1, ramp[l])) | color(heat_color(l, 12)));
    char title[96];
    std::snprintf(title, sizeof(title), " attention heatmap  block %d  (token %u) ",
                  layer, m.token);
    return window(text(title),
                  vbox({ vbox(std::move(grid)),
                         text(""),
                         hbox({ text("low ") | dim, hbox(std::move(legend)), text(" high") | dim }),
                         text("rows = query position, columns = key position (causal)") | dim }));
}

Element frame(int view, const DashboardModel& m, const FlameGraph& fg, const AttentionStore& attn,
              int attn_layer, const StringInternTable& names, double uptime, bool paused, bool ws_on) {
    auto tab = [&](int i, const char* label) {
        auto e = text(std::string(" ") + label + " ");
        return (i == view) ? (e | bold | bgcolor(Color::Blue) | color(Color::White)) : (e | dim);
    };
    auto header = hbox({ text(" llmscope ") | bold | bgcolor(Color::Blue) | color(Color::White),
        text("  "), tab(0, "1 Dashboard"), tab(1, "2 Flamegraph"), tab(2, "3 Attention"),
        text(fmt("   %.0f ev/s", m.events_per_sec)),
        text(fmt("   up %.1fs", uptime)),
        ws_on ? text("  WS") | color(Color::GreenLight) : text(""),
        filler(),
        text(paused ? " PAUSED " : " LIVE ") | bold
            | bgcolor(paused ? Color::Yellow : Color::Green) | color(Color::Black) });

    Element body;
    if (view == 1)      body = render_flamegraph(fg, names);
    else if (view == 2) body = render_attention(attn, attn_layer);
    else                body = render_dashboard(m, names);

    auto footer = hbox({ text(" 1/2/3 ") | inverted, text(" switch view   "),
        text(" p ") | inverted, text(" pause   "), text(" q ") | inverted, text(" quit   "),
        filler(), text(fmt("window %.0f events", static_cast<double>(m.window_events))) | dim });

    return vbox({ header, separator(), body | flex, separator(), footer }) | border;
}

}  // namespace

int main(int argc, char** argv) {
    int layers = 12, view = 0, ws_port = 0;
    bool snapshot = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "--snapshot") snapshot = true;
        else if (a == "--ws" && i + 1 < argc) ws_port = std::atoi(argv[++i]);
        else if (a == "--view" && i + 1 < argc) {
            const std::string v = argv[++i];
            view = (v == "flame" || v == "1") ? 1 : (v == "attention" || v == "2") ? 2 : 0;
        } else if (a == "-h" || a == "--help") {
            std::printf("usage: %s [--layers L] [--view dashboard|flame|attention] [--ws PORT] [--snapshot]\n",
                        argv[0]);
            return 0;
        }
    }

    StringInternTable names;
    auto queue_ptr   = std::make_unique<EventQueue>();
    auto history_ptr = std::make_unique<EventHistory>();
    AttentionStore attn;
    AggregatorParams params; params.warmup = 4; params.k_sigma = 5.0;
    Aggregator aggregator(*queue_ptr, *history_ptr, params);

    std::atomic<bool> paused{false};
    const auto t0 = std::chrono::steady_clock::now();
    std::jthread producer([&](std::stop_token st) {
        synth_loop(st, *queue_ptr, attn, layers, paused, names,
                   snapshot ? 6 : -1, snapshot ? 2 : -1);
    });

    const int attn_layer = layers / 2;

    // Optional WebSocket streaming of JSON snapshots.
#if defined(__unix__) || defined(__APPLE__)
    ws::WebSocketServer ws;
    std::atomic<bool> ws_run{false};
    std::thread ws_thread;
    if (ws_port > 0 && ws.start(static_cast<std::uint16_t>(ws_port))) {
        ws_run = true;
        ws_thread = std::thread([&] {
            while (ws_run.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                std::vector<TraceEvent> snap; history_ptr->snapshot(snap, 500);
                std::ostringstream os; to_json(os, snap, names);
                ws.broadcast(os.str());
            }
        });
    }
    const bool ws_on = ws_run.load();
#else
    const bool ws_on = false;
#endif

    auto build = [&] {
        std::vector<TraceEvent> snap; history_ptr->snapshot(snap, 3000);
        const double uptime = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto model = build_dashboard_model(snap, aggregator.snapshot(), uptime);
        const auto fg = build_flamegraph(snap);
        return frame(view, model, fg, attn, attn_layer, names, uptime, paused.load(), ws_on);
    };

    if (snapshot) {
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        producer.request_stop();
        aggregator.stop();
        auto scr = Screen::Create(Dimension::Fixed(104), Dimension::Fixed(34));
        Render(scr, build());
        std::cout << scr.ToString() << "\n";
#if defined(__unix__) || defined(__APPLE__)
        if (ws_run.load()) { ws_run = false; if (ws_thread.joinable()) ws_thread.join(); ws.stop(); }
#endif
        return 0;
    }

    auto screen = ScreenInteractive::Fullscreen();
    auto renderer = Renderer([&] { return build(); });
    renderer |= CatchEvent([&](Event e) {
        if (e == Event::Character('q') || e == Event::Escape) { screen.Exit(); return true; }
        if (e == Event::Character('p')) { paused = !paused.load(); return true; }
        if (e == Event::Character('1')) { view = 0; return true; }
        if (e == Event::Character('2')) { view = 1; return true; }
        if (e == Event::Character('3')) { view = 2; return true; }
        if (e == Event::Tab)            { view = (view + 1) % 3; return true; }
        return false;
    });

    std::atomic<bool> run{true};
    std::thread refresher([&] {
        while (run.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(66));
                             screen.PostEvent(Event::Custom); }
    });
    screen.Loop(renderer);
    run = false; refresher.join(); producer.request_stop();
#if defined(__unix__) || defined(__APPLE__)
    if (ws_run.load()) { ws_run = false; if (ws_thread.joinable()) ws_thread.join(); ws.stop(); }
#endif
    return 0;
}
