# MTiny-LLM Build Status (2026-11-26)

## ✅ Completed

### Build System
- CMake configuration with Visual Studio 17 2022 generator
- Cross-platform CMakePresets.json (Windows/Linux/macOS)
- Build scripts (build.bat, build.sh)
- Ninja build support for faster builds

### Dependencies
- Vulkan SDK 1.4.304.0 (for glslc shader compiler)
- llama.cpp submodule (ggml + llama.cpp)
- CMake 3.30+, Ninja 1.12+

### Core Library (mtiny-core.lib)
- **Types & Data Structures**: DataType, Shape, MemoryType, BufferDesc, Error, PipelineStageFlags
- **Tensor**: Multi-dimensional tensor with metadata, views, slices, mapping
- **Buffer**: Abstract buffer with host/device memory management, pools
- **Backend Abstraction**: Virtual interface for CPU/Metal/Vulkan backends
- **Model**: GGUF loading via llama.cpp, weight extraction, tokenization
- **Context**: KV cache, sampler (top-k, top-p, temperature), generation loop
- **API**: C API (mtiny_initialize, mtiny_backend_create, mtiny_model_load_gguf, mtiny_context_create, mtiny_generate, mtiny_tokenize, mtiny_detokenize)

### CPU Backend (mtiny-cpu.lib)
- **CpuBackend**: Vulkan instance/device/queue/command pool creation via lavapipe
- **CpuBuffer**: Host-visible buffer with memory mapping
- **CpuShaderModule**: SPIR-V module loading
- **CpuPipeline**: Compute pipeline with descriptor set layouts
- **CpuComputeGraph**: Command recording (dispatch, barrier, copy)
- **CpuDescriptorSet**: Descriptor set with buffer/image writes
- **Kernel Stubs**: matmul, attention, norm, activation, elementwise, quantize

### Example Application
- simple_inference.cpp - End-to-end inference using C API
- Builds to `mtiny-simple.exe`

## ⚠️ Known Issues (Working Around)

1. **MSVC Union Issue**: `CpuComputeGraph::Command` union with non-trivial members - Fixed by storing all command types as struct members instead of union
2. **Shader Compilation**: glslc not integrated in CMake for MSVC - Manual step required
3. **Context Operations**: `layer_forward`, `attention_forward`, `ffn_forward` are stubbed

## 🔧 Next Steps (Priority Order)

### 1. Implement CPU Backend Compute Kernels (HIGH)
**Location**: `core/src/cpu/kernels/*.cpp` and `core/src/cpu/shaders/*.comp.glsl`

Operations needed:
- **matmul**: GEMM kernel (FP16/FP32/INT8)
- **attention**: Q*K^T, softmax, *V with RoPE
- **norm**: RMSNorm, LayerNorm
- **activation**: SiLU, GELU, ReLU
- **elementwise**: Add, mul, residual
- **quantize**: Q4_K, Q4_0, Q8_0, dequantize

Each kernel needs:
- GLSL compute shader (`.comp.glsl`)
- C++ host code to launch shader via `CpuComputeGraph`
- SPIR-V compilation step in CMake

### 2. Implement Context Operations (HIGH)
**Location**: `core/src/context.cpp`

Replace stubs in:
- `Context::forward()` - Embedding lookup, layer loop, output norm, output projection
- `Context::layer_forward()` - Attention + residual, FFN + residual
- `Context::attention_forward()` - QKV proj, RoPE, attention scores, KV cache, output proj
- `Context::ffn_forward()` - Gate/Up, SiLU, Down

### 3. Compile GLSL Shaders to SPIR-V (MEDIUM)
**Tool**: `glslc` from Vulkan SDK
```bash
glslc -o shaders/matmul.spv shaders/matmul.comp.glsl
```

Add to CMake as custom command (works on Linux/macOS, manual on Windows MSVC)

### 4. Add RoPE and Quantization Kernels (MEDIUM)
- RoPE: rotary position embedding in attention
- Quantized matmul: Q4_K * FP16, etc.

### 5. Metal & Vulkan Backends (LOW)
- Metal: Metal Performance Shaders for Apple Silicon
- Vulkan: Discrete GPU support (NVIDIA/AMD)

## 📁 Key Files

| File | Purpose |
|------|---------|
| `core/include/mtiny/backend.h` | Backend abstraction interface |
| `core/include/mtiny/context.h` | Inference context |
| `core/src/context.cpp` | Generation logic (stubs need implementation) |
| `core/src/cpu/cpu_backend_impl.h` | CPU backend internal classes |
| `core/src/cpu/kernels/*.cpp` | Kernel launch code (stubs) |
| `core/src/cpu/shaders/*.comp.glsl` | GLSL compute shaders (to be written) |
| `examples/simple_inference.cpp` | Demo application |

## 🚀 Quick Test

```powershell
cd C:\Users\kumar\MTiny-LLM
# Download model
curl.exe -L -o tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

# Run (currently uses llama.cpp internally, not MTiny CPU backend)
.\build\examples\Release\mtiny-simple.exe tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf "Hello!"
```

## 📝 Notes

- The current executable runs but uses llama.cpp's internal graph execution (FLASH_ATTN_EXT), not MTiny's Vulkan compute shaders
- To use MTiny's CPU backend, the kernel stubs must be replaced with actual Vulkan compute shader dispatches
- The backend abstraction is designed correctly - Metal/Vulkan backends can be added later with same interface
- All weight loading/tokenization works via llama.cpp integration