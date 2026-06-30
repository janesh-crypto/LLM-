# llmscope

Non-invasive telemetry, tracing, and replay for local llama.cpp transformer
inference. Think TensorBoard + Wireshark + btop, but pointed at the inside of a
model as it runs.

All seven phases are implemented: the non-invasive hook (Phase 1); the lock-free
transport and history layer plus the background aggregator (Phases 2-3); the live
FTXUI terminal UI with dashboard, op flame graph, and attention heatmap views
(Phases 4-5); JSON/CSV export plus binary record/replay and multi-session filtering
(Phase 6); and the throughput-oriented stat kernel plus a WebSocket streaming server
(Phase 7). Everything downstream of the hook reads the same history ring and event
interfaces.

## What is implemented

**The hook (Phase 1).** Instrumentation rides on llama.cpp's public
`llama_context_params.cb_eval` scheduler callback plus a thin bracket around
`llama_decode`. No patched llama, no private headers. Each ggml graph node becomes
one `TraceEvent` with timing, shape, dtype, device, and (for contiguous F32
tensors) activation statistics. (`adapters/llama_adapter`, `session`)

**The event model.** `TraceEvent` is a trivially-copyable POD (names interned to
`uint32_t`, never stored as `std::string`); a `static_assert` enforces it. That
contract is exactly what makes the lock-free history ring safe.
(`core/types.hpp`)

**Node-name grammar.** ggml names (`attn_norm-0`, `ffn_up-12`, `kq_soft_max-3`,
`result_output`, ...) map to a logical layer type + block index.
(`adapters/name_grammar.hpp`)

**Stat kernel.** Single-pass mean/stddev/min/max/sparsity with NaN / Inf /
explosion detection. (`instrumentation/stats.hpp`)

**OpenTelemetry context.** 128-bit trace id per request, 64-bit span ids per
token / node, W3C `traceparent`-formattable. (`core/trace_context.hpp`)

**Lock-free transport (Phase 2).** A single-producer / single-consumer ring
(`transport/spsc_ring.hpp`) hands finished events from the inference thread to a
background thread without locking or blocking; it drops and counts on overflow so
the inference thread never stalls.

**Background aggregator (Phase 2).** A `std::jthread` worker
(`pipeline/aggregator.hpp`) drains the queue, keeps per-layer EWMA latency
statistics, flags latency-spike anomalies (tested against the prior baseline, with
a relative variance floor so a near-zero early variance cannot manufacture false
spikes), and writes into the history ring.

**Multi-reader history (Phase 3).** A per-slot seqlock overwrite buffer
(`history/ring_buffer.hpp`) lets many readers (exporters, the future TUI) snapshot
recent events concurrently with the single writer, with no torn reads. Validated
under contention: millions of reads across multiple threads, zero torn reads.

**Live TUI (Phases 4-5).** An FTXUI terminal UI (`apps/llmscope-tui`) reads the
history ring and attention store each frame. Three views switch with keys 1/2/3 or
Tab: a dashboard (per-layer-type latency, slowest blocks, anomaly feed; model in
`ui/dashboard_model.hpp`), an aggregated op flame graph (`viz/flamegraph.hpp`,
root -> layer type -> node by cumulative time), and an attention heatmap
(`viz/heatmap.hpp` + `viz/attention_store.hpp`, the latest kq_soft_max matrix
downsampled and quantized). Each view's layout is a pure, unit-tested function of
a snapshot; FTXUI only renders it. `--snapshot --view ...` renders one frame to
stdout with no terminal, for CI/preview.

**Record / replay + multi-session (Phase 6).** `record/recorder.hpp` writes a binary
trace (header + the trivially-copyable event array + interned names) that reads back
byte-identical for offline replay; `RecorderSink` captures a live session.
`record/session.hpp` filters or summarizes a stream by `session_id` so several models
can be traced at once.

**Performance + streaming (Phase 7).** `instrumentation/stats_fast.hpp` is a
multi-accumulator stat kernel that the compiler autovectorizes, with a branchless
non-finite check that falls back to the scalar reference so results stay identical
(measured ~1.2x at -O2, ~2.0x at -O3 -march=native on 8M floats). `net/websocket.hpp`
implements the RFC 6455 handshake (SHA-1 + base64) and frame encoding; `net/ws_server.hpp`
is a POSIX server that broadcasts JSON trace snapshots to connected clients
(`llmscope-tui --ws PORT`).

**Export (Phase 6).** Dependency-free JSON and CSV exporters
(`export/json_export.hpp`, `export/csv_export.hpp`) serialize a history snapshot,
including each event's traceparent.

What is **not** here yet: the FTXUI terminal UI, the attention heatmap, the op
flame graph, the replay timeline, and WebSocket streaming. They are readers of the
history ring and sinks on the same interfaces, so they slot in without disturbing
the core.

## Two ways events flow

```
                          buffered mode (synchronous CLI)
  llama_decode --cb_eval--> LlamaCppAdapter --> internal vector --> StdoutSink

                          streaming mode (pipeline)
  llama_decode --cb_eval--> LlamaCppAdapter --> SpscRing --> Aggregator(jthread)
                                                              |  rolling stats
                                                              |  spike flagging
                                                              v
                                                          HistoryRing  --> exporters / (future) TUI
```

`LlamaCppAdapter::set_producer(&queue)` switches the adapter from buffered to
streaming. The CLI uses buffered mode; the pipeline demo uses streaming mode.

## Layout

```
include/llmscope/
  core/            clock, enums, POD types, string interning, OTel trace context
  instrumentation/ activation stat kernel
  adapters/        backend-agnostic interfaces, node-name grammar, llama.cpp hook
  transport/       SPSC lock-free queue + producer interface
  history/         multi-reader seqlock overwrite ring
  pipeline/        background aggregator (rolling stats + spike detection)
  export/          JSON + CSV exporters
  record/          binary record/replay + session filtering
  net/             RFC 6455 WebSocket handshake/framing + POSIX server
  ui/              pure dashboard view-model (no TUI dependency)
  viz/             flame graph, attention heatmap, attention store (pure)
  sink/            stdout sink (synchronous consumer)
  session/         model/context lifecycle + decode bracket
src/               the two TUs that touch llama/ggml headers
apps/llmscope-cli/      runnable tracer (needs a GGUF model)
apps/pipeline-demo/     end-to-end pipeline on synthetic events (no model needed)
apps/llmscope-tui/      live FTXUI UI: dashboard / flamegraph / attention (no model)
tests/                  Catch2 unit + concurrency + viz/record/net tests
tests/mock_llama/       mock ggml/llama backend; runs the real adapter+session
                        hook path end-to-end with no GGUF model or llama build
```

The pure logic is header-only and llama-free, so the tests and the pipeline demo
build and run without compiling llama.cpp at all.

## Build

Requires CMake >= 3.20, a C++20 compiler, and (for the CLI) the llama.cpp
toolchain. llama.cpp and Catch2 are fetched via `FetchContent`.

```bash
# full build (fetches llama.cpp, FTXUI, Catch2 via FetchContent)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# trace a real model
./build/llmscope-cli --model /path/to/model.gguf --predict 32 --verbose

# end-to-end pipeline on synthetic data (no model): streams events through the
# SPSC queue + aggregator + history ring, then writes llmscope-trace.{json,csv}
./build/llmscope-pipeline-demo --tokens 8 --layers 12

# live terminal UI on synthetic data (no model); keys 1/2/3 switch views, q quits
./build/llmscope-tui --layers 12
# stream JSON trace snapshots over WebSocket while the UI runs:
./build/llmscope-tui --ws 8080
# render one frame of any view to stdout without a terminal (CI / preview):
./build/llmscope-tui --view dashboard  --snapshot
./build/llmscope-tui --view flame      --snapshot
./build/llmscope-tui --view attention  --snapshot

# tests (includes the concurrency stress tests)
ctest --test-dir build --output-on-failure
```

Model-free build (skips the llama.cpp fetch entirely) - builds and runs the unit
suite, the adapter integration test, the pipeline demo, and the TUI:

```bash
cmake -S . -B build -DLLMSCOPE_BUILD_CLI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`ctest` runs two suites: `unit` (the Catch2 tests) and `adapter_integration`
(the real `LlamaCppAdapter` + `Session` driven through a mock ggml/llama backend
that fires the eval callback over a synthetic transformer graph - so the hook path
is verified with no model). On a terminal-less CI box, render a frame with
`llmscope-tui --view <v> --snapshot`.

CUDA: add `-DLLMSCOPE_CUDA=ON`. System llama instead of vendored:
`-DLLMSCOPE_SYSTEM_LLAMA=ON`. Skip the TUI/FTXUI fetch: `-DLLMSCOPE_BUILD_TUI=OFF`.

> Heads up: `EventHistory` (~13 MB) and `EventQueue` (~3 MB) must be heap-allocated,
> never placed on the stack. The demo shows the canonical `std::make_unique` pattern.

## A note on llama.cpp API drift

The session uses the current API: `llama_model_load_from_file`,
`llama_init_from_model`, `llama_model_get_vocab`, the `llama_sampler` chain, and
`llama_vocab_is_eog`. Very old checkouts used `llama_load_model_from_file` /
`llama_new_context_with_model`. Pin `GIT_TAG` in `CMakeLists.txt` to a known-good
release tag for reproducible builds.

## How the hook works

`cb_eval` is invoked by the ggml scheduler twice per node: `ask=true` before it
computes, `ask=false` after. The adapter stamps `now_ns()` on the first and
measures latency on the second, then reads the output tensor's name, shape, dtype,
device, and a capped activation-stat sample (contiguous F32 only). Each node
becomes one `TraceEvent` parented under the current token span. `Session` brackets
each `llama_decode` to produce the token span.

The heavy lifting that used to happen inline (rolling statistics, history
bookkeeping, anomaly thresholds, formatting) now lives on the aggregator thread;
the inference thread does a one-pass stat reduction and a single non-blocking queue
push, nothing more.

## Status

All phases implemented and verified:

- **Phase 1 (done)** non-invasive ggml/llama hook, POD trace events, stat kernel, OTel context.
- **Phases 2-3 (done)** lock-free SPSC transport, multi-reader seqlock history ring, background aggregator with anomaly detection.
- **Phase 4 (done)** FTXUI live dashboard.
- **Phase 5 (done)** op flame graph + attention heatmap views.
- **Phase 6 (done)** JSON/CSV export, binary record/replay, multi-session filtering.
- **Phase 7 (done)** autovectorized stat kernel + RFC 6455 WebSocket streaming server.

## Extension points

- New runtime? Implement the adapter contract; the stream format and every
  consumer stay identical.
- New consumer (TUI, websocket, recorder)? Implement `Sink`, or read the history
  ring via `snapshot()`.
- New node names from a future llama.cpp? Extend `parse_node_name` only.

## What has been verified

Built and run with the commands above (model-free configuration):

- The full `CMakeLists.txt` configures and builds (FTXUI + Catch2 fetched and compiled).
- `ctest` is green: `unit` (Catch2, 275 assertions across the stat kernel, name
  grammar, OTel context, transport, history seqlock, aggregator, dashboard model,
  flame graph, heatmap, recorder round-trip, session filter, and WebSocket protocol)
  and `adapter_integration` (the real adapter + session over the mock backend,
  asserting node counts, layer-type classification, and detection of an injected
  NaN and an exploded tensor).
- The WebSocket server is exercised over a real loopback socket (RFC 6455 handshake
  vector + a broadcast frame received and decoded).
- `llmscope-pipeline-demo` runs the full SPSC -> aggregator -> history pipeline and
  writes JSON/CSV; `llmscope-tui` renders all three views.

The one path that requires a real environment is `llmscope-cli` against an actual
GGUF model: it needs a model file and a llama.cpp library build. The adapter logic
that wraps llama.cpp is validated against the mock backend instead; the llama API
surface it depends on is small and pinned (see the note above).
