<div align="center">

# MTiny-LLM

**A small, portable LLM inference engine built around Vulkan compute.**

Run GGUF language models on Vulkan-capable GPUs, integrated graphics, or a CPU through
[lavapipe](https://docs.mesa3d.org/drivers/llvmpipe.html) — with no CUDA, Metal, or other
vendor-specific runtime required.

</div>

---

## Why MTiny-LLM?

On-device inference usually means either a large general-purpose engine or a runtime tied to
one vendor. Vulkan is the portable GPU-compute API that already exists on Android, Linux,
Windows, and many embedded boards, so MTiny-LLM treats it as the first-class backend.

- **Vulkan compute.** The engine dispatches GLSL compute shaders for the transformer
  operations instead of hiding them behind a vendor library.
- **Small and readable.** The core is intentionally compact enough to follow end to end,
  which makes it useful as a reference for quantized transformer inference.
- **Runs where Vulkan runs.** That includes discrete and integrated GPUs, plus CPU-only
  machines through lavapipe.
- **GGUF input.** Models are loaded through llama.cpp's GGUF reader and tokenizer; weights
  are then fed to MTiny's own compute path.

---

## Current status

| Component | Status |
| --- | --- |
| Core engine: GGUF load, tokenizer, KV cache, sampler, transformer loop | The full pipeline executes on Vulkan, but output is not correct yet. Loading, tokenization, and the transformer layers all run; the hidden state collapses to zeros partway through the layers, so the sampled tokens are not meaningful. This is the active debugging target. |
| Vulkan compute backend (`mtiny-cpu`) | Working on Vulkan devices, including lavapipe; kernel coverage is still expanding |
| Native quantized kernels | In progress; quantized weights are dequantized to FP16 at load time, and several ops still fall back to scalar C++ |
| Metal backend | Scaffolded only; no implementation yet |
| Android client | Kotlin + Compose + JNI wrapper checked in; needs Android SDK/NDK to build |
| iOS client | SwiftUI + Objective-C++ bridge checked in; inference is blocked until the Metal backend exists |
| Web chat shell (`mobile-ui`) | React/Vite UI with a native bridge contract and a browser demo host |

> The backend is named `mtiny-cpu` for historical reasons. It is a Vulkan-compute backend:
> it prefers a CPU Vulkan device (lavapipe) when one is present and otherwise uses any
> Vulkan device with a compute queue.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  CLI / C API / Android JNI / iOS bridge / React chat shell   │
├──────────────────────────────────────────────────────────────┤
│  mtiny-core                                                 │
│  model + tokenizer · context + KV cache · sampler · tensors  │
├──────────────────────────────────────────────────────────────┤
│  mtiny-cpu                                                  │
│  Vulkan device/buffers/pipelines · GLSL compute kernels      │
├──────────────────────────────────────────────────────────────┤
│  Vulkan device: lavapipe (CPU) or native GPU                 │
└──────────────────────────────────────────────────────────────┘
             llama.cpp is used for GGUF loading/tokenization
             and as a ground-truth oracle in the test tools.
```

---

## Project layout

```
MTiny-LLM/
├── core/
│   ├── include/mtiny/      # public C and C++ API
│   └── src/
│       ├── api.cpp         # high-level engine + C API
│       ├── model.cpp       # GGUF metadata, weights, tokenizer
│       ├── context.cpp     # KV cache, sampler, generation loop
│       ├── tensor.cpp      # tensor views/slices/mapping
│       ├── buffer.cpp      # host/device buffer abstractions
│       ├── cpu_reference.cpp  # F32 reference forward pass (oracle)
│       ├── cpu/            # Vulkan-compute backend + GLSL shaders
│       ├── metal/          # Metal backend scaffold
│       └── vulkan/         # dedicated Vulkan backend scaffold
├── examples/               # mtiny-simple, mtiny-ref, mtiny-gt
├── android/                # Kotlin/Compose app + JNI bridge
├── ios/                    # SwiftUI app + Objective-C++ bridge
├── mobile-ui/              # React/Vite chat UI and bridge contract
├── cmake/                  # SPIR-V embedding helper
├── bench/                  # benchmarks (placeholder)
├── docs/                   # documentation (placeholder)
└── third_party/llama.cpp   # GGUF/tokenizer dependency (submodule)
```

---

## Build

### Requirements

- C++17 compiler (GCC 9+, Clang 10+, or MSVC 2019+)
- CMake 3.20+
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 1.2+ (loader, headers, and `glslc`)
- Ninja if you use the shipped CMake presets
- Git LFS for the checked-in TinyLlama model

### Configure and compile

```bash
git clone https://github.com/wxkesh07/MTiny-LLM.git
cd MTiny-LLM
git submodule update --init --recursive
git lfs pull

cmake --preset=default -S . -B build/default
cmake --build build/default --preset=release --parallel
```

Without Ninja, use the plain CMake flow:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

If `glslc` is not on `PATH`, set `VULKAN_SDK` or add the Vulkan SDK `Bin` directory to
`PATH`; the build compiles the GLSL shaders into embedded SPIR-V at configure/build time.

---

## Run

```bash
./build/default/examples/mtiny-simple tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  "Explain Vulkan in one sentence."
```

On Windows the executable is under the matching configuration directory, for example
`build\default\examples\Release\mtiny-simple.exe`.

### Correctness tools

`examples/` also builds two useful comparison programs:

```bash
# F32 reference implementation: readable transformer math, no Vulkan.
./build/default/examples/mtiny-ref tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf "Hello"

# llama.cpp's own forward pass: prints top-5 logits and a greedy completion.
./build/default/examples/mtiny-gt tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf "Hello"
```

`mtiny-ref` and `mtiny-gt` are the oracles for checking the Vulkan path: a mismatch in the
reference driver points at transformer math, while a mismatch only in `mtiny-simple` points
at the compute plumbing.

---

## Mobile clients

- **Android** (`android/`): Kotlin + Jetpack Compose UI with a JNI bridge around the C API.
  Open the folder in Android Studio, provide the SDK/NDK and Vulkan `glslc`, then build the
  `app` module. See [MOBILE_BUILD.md](MOBILE_BUILD.md) for the model-file locations and
  backend notes.
- **iOS** (`ios/`): SwiftUI UI with an Objective-C++ bridge. The app builds with XcodeGen,
  but inference cannot run yet: the CPU backend needs Vulkan, which iOS does not provide,
  and the Metal backend is still a scaffold. See [MOBILE_BUILD.md](MOBILE_BUILD.md).
- **Web UI** (`mobile-ui/`): a React/Vite chat interface that talks to a native host when
  one injects `window.MTinyNative`, and otherwise runs a canned browser demo host for UI
  development.

---

## Design notes and known limits

- The loader uses llama.cpp for GGUF parsing and tokenization. Quantized tensors are
  dequantized to FP16 before being uploaded, so the current engine is not yet a native
  quantized-inference engine.
- The Vulkan kernels cover the main transformer path, but some operations still use scalar
  C++ fallbacks. Kernel coverage and performance work are ongoing.
- FP16 storage is used for activations and weights; devices without the required Vulkan
  features are rejected during backend initialization.
- No benchmark numbers are checked in yet. The empty benchmark table in earlier drafts was
  intentional placeholder space, not measured data.

---

## Roadmap

- [x] Vulkan device, buffers, pipelines, and compute dispatch
- [x] GGUF model loading and tokenization
- [x] Full Vulkan pipeline runs (embedding → layers → sampler); output correctness is under debug (hidden state collapses to zeros in transformer layers)
- [x] F32 reference forward pass and llama.cpp ground-truth comparison
- [ ] Native quantized dequant/matmul kernels (remove scalar fallbacks)
- [ ] Token-by-token correctness test suite against the reference
- [ ] KV-cache and dispatch optimization
- [ ] Metal backend for iOS/macOS
- [ ] Polished Android and iOS packaging
- [ ] More model families (Qwen, Phi, small Gemma variants)

---

## Contributing

Contributions are welcome, especially kernel work, benchmarks on new Vulkan devices,
mobile backend work, and documentation.

1. Fork the repository.
2. Create a branch: `git checkout -b feature/your-feature`.
3. Commit your changes and open a pull request.

For large changes, please open an issue first.

---

## Acknowledgements

- [llama.cpp / ggml](https://github.com/ggerganov/llama.cpp) for the GGUF format,
  tokenizer, and ground-truth tooling
- [TinyLlama](https://github.com/jzhang38/TinyLlama) as the primary validation model
- [Mesa lavapipe](https://docs.mesa3d.org/) for Vulkan compute on the CPU
