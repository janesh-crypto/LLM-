cmake_minimum_required(VERSION 3.20)
project(llmscope LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LLMSCOPE_BUILD_TESTS  "Build unit tests"                       ON)
option(LLMSCOPE_BUILD_CLI    "Build the CLI (requires llama.cpp)"     ON)
option(LLMSCOPE_BUILD_TUI    "Build the live TUI (fetches FTXUI)"     ON)
option(LLMSCOPE_BUILD_MOCK_TEST "Build the model-free adapter integration test" ON)
option(LLMSCOPE_SYSTEM_LLAMA "Use a system-installed llama.cpp"       OFF)
option(LLMSCOPE_CUDA         "Build the vendored llama.cpp with CUDA" OFF)

include(FetchContent)

find_package(Threads REQUIRED)

# Header-only interface library. The pure logic (types, intern, trace context,
# stats, name grammar, sink, transport, history, pipeline, export) lives here and
# has NO llama dependency, so tests, the pipeline demo, and downstream consumers
# can use it without building llama.cpp.
add_library(llmscope_headers INTERFACE)
target_include_directories(llmscope_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(llmscope_headers INTERFACE cxx_std_20)
target_link_libraries(llmscope_headers INTERFACE Threads::Threads)

# ---------------------------------------------------------------------------
# CLI + adapter library (needs llama.cpp)
# ---------------------------------------------------------------------------
if(LLMSCOPE_BUILD_CLI)
  if(LLMSCOPE_SYSTEM_LLAMA)
    find_package(Llama REQUIRED)
  else()
    set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
    if(LLMSCOPE_CUDA)
      set(GGML_CUDA ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
      llama_cpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG        master      # pin to a release tag (e.g. b4400) for reproducible builds
    )
    FetchContent_MakeAvailable(llama_cpp)
  endif()

  add_library(llmscope STATIC
    src/adapters/llama_adapter.cpp
    src/session/session.cpp)
  target_include_directories(llmscope PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(llmscope PUBLIC llmscope_headers llama ggml)

  add_executable(llmscope-cli apps/llmscope-cli/main.cpp)
  target_link_libraries(llmscope-cli PRIVATE llmscope)
endif()

# ---------------------------------------------------------------------------
# Pipeline demo (no llama needed: synthetic events through the full pipeline)
# ---------------------------------------------------------------------------
add_executable(llmscope-pipeline-demo apps/pipeline-demo/main.cpp)
target_link_libraries(llmscope-pipeline-demo PRIVATE llmscope_headers)

# ---------------------------------------------------------------------------
# Live TUI dashboard (Phase 4). Fetches FTXUI; reads the history ring.
# ---------------------------------------------------------------------------
if(LLMSCOPE_BUILD_TUI)
  set(FTXUI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(FTXUI_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
  set(FTXUI_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    ftxui
    GIT_REPOSITORY https://github.com/ArthurSonzogni/FTXUI.git
    GIT_TAG        v5.0.0
  )
  FetchContent_MakeAvailable(ftxui)

  add_executable(llmscope-tui apps/llmscope-tui/main.cpp)
  target_link_libraries(llmscope-tui
    PRIVATE llmscope_headers ftxui::screen ftxui::dom ftxui::component)
endif()

# ---------------------------------------------------------------------------
# Model-free adapter integration test. Compiles the REAL adapter + session TUs
# against a mock ggml/llama backend that drives the eval callback with a synthetic
# transformer graph, so the hook path is exercised without a GGUF model or a
# llama.cpp build. Runs anywhere; part of ctest.
# ---------------------------------------------------------------------------
if(LLMSCOPE_BUILD_MOCK_TEST)
  add_executable(llmscope-mock-test
    src/adapters/llama_adapter.cpp
    src/session/session.cpp
    tests/mock_llama/mock_llama.cpp
    tests/mock_llama/mock_integration.cpp)
  # The mock headers must shadow any real ggml/llama headers for this target only.
  target_include_directories(llmscope-mock-test BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/mock_llama/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(llmscope-mock-test PRIVATE Threads::Threads)
endif()

# ---------------------------------------------------------------------------
# Tests (no llama needed)
# ---------------------------------------------------------------------------
if(LLMSCOPE_BUILD_TESTS)
  FetchContent_Declare(
    catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.7.1
  )
  FetchContent_MakeAvailable(catch2)

  add_executable(llmscope-tests
    tests/test_main.cpp
    tests/test_advanced.cpp
    tests/test_ui.cpp
    tests/test_phase567.cpp)
  target_link_libraries(llmscope-tests PRIVATE llmscope_headers Catch2::Catch2WithMain)

  enable_testing()
  add_test(NAME unit COMMAND llmscope-tests)
  if(LLMSCOPE_BUILD_MOCK_TEST)
    add_test(NAME adapter_integration COMMAND llmscope-mock-test)
  endif()
endif()
