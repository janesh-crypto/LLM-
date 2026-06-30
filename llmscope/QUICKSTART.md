# llmscope - Quickstart

Non-invasive telemetry, tracing, and replay for local llama.cpp inference.
TensorBoard + Wireshark + btop, for LLMs.

## 0. Prerequisites

- A C++20 compiler (GCC 12+, Clang 15+, or MSVC 2022)
- CMake >= 3.20
- Git and a network connection (CMake fetches FTXUI / Catch2, and llama.cpp for the CLI)
- For the real-model CLI only: enough disk/RAM to build llama.cpp and a .gguf model

Unzip, then `cd llmscope`.

## 1. Fastest path - build and verify, no model needed

This builds the unit tests, the adapter integration test, the pipeline demo, and
the terminal UI. It does NOT compile llama.cpp.

```bash
cmake -S . -B build -DLLMSCOPE_BUILD_CLI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Expected: `100% tests passed ... out of 2` (suites `unit` and `adapter_integration`).

- `unit` runs the Catch2 suite (stat kernel, name grammar, trace context, lock-free
  transport, history seqlock, aggregator, dashboard model, flame graph, heatmap,
  trace record/replay, session filter, WebSocket protocol + a loopback handshake).
- `adapter_integration` runs the REAL adapter + session through a mock ggml/llama
  backend - the hook path is exercised with no GGUF model.

## 2. See it move (synthetic data, no model)

```bash
# End-to-end pipeline: synthetic events -> SPSC queue -> aggregator -> history ring,
# then writes llmscope-trace.json and llmscope-trace.csv in the current directory.
./build/llmscope-pipeline-demo --tokens 8 --layers 12

# Live terminal UI. Keys: 1 dashboard, 2 flame graph, 3 attention, Tab cycles,
# p pauses, q quits.
./build/llmscope-tui --layers 12

# Stream JSON trace snapshots over WebSocket while the UI runs (ws://localhost:8080):
./build/llmscope-tui --ws 8080

# Render ONE frame of any view to stdout with no terminal (good for CI / SSH):
./build/llmscope-tui --view dashboard  --snapshot
./build/llmscope-tui --view flame      --snapshot
./build/llmscope-tui --view attention  --snapshot
```

If a view looks cramped, make your terminal window larger (>= ~104 cols).

## 3. Trace a real model (CLI)

This compiles llama.cpp via FetchContent the first time (several minutes).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # CLI is ON by default
cmake --build build -j

./build/llmscope-cli --model /path/to/model.gguf --predict 32 --verbose
```

Grab a small GGUF (e.g. a 1-3B instruct model) from Hugging Face for a quick run.

### Useful CMake flags
- `-DLLMSCOPE_BUILD_CLI=OFF`   skip the llama.cpp build (default for sections 1-2)
- `-DLLMSCOPE_BUILD_TUI=OFF`   skip the FTXUI fetch/build
- `-DLLMSCOPE_SYSTEM_LLAMA=ON` link a system-installed llama.cpp instead of vendored
- `-DLLMSCOPE_CUDA=ON`         build the vendored llama.cpp with CUDA

## 4. Replay a recorded trace

`record/recorder.hpp` writes a binary `.llmscope` trace (header + events + interned
names) that reads back byte-identical via `read_trace(path, events, names)`. Feed the
loaded events to any sink, exporter, or the dashboard model - same interfaces as live.

## Troubleshooting

- Old sub-project CMake minimums under CMake 4.x: add `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`.
- No Ninja required; the default Makefiles generator works (`-G Ninja` optional if installed).
- FetchContent needs network access to github.com on the first configure.
- `EventHistory`/`EventQueue` are large; the demo shows the required `std::make_unique`
  (heap) pattern - never put them on the stack.

See README.md for architecture, the full file layout, and what has been verified.
