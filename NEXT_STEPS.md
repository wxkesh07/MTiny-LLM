# MTiny-LLM - Next Development Steps

## Current State (2026-11-26)

**Build Status**: ✅ SUCCESS
- `mtiny-core.lib` - Core abstraction layer
- `mtiny-cpu.lib` - CPU backend (Vulkan/lavapipe stubs)
- `mtiny-simple.exe` - Example application (runs but uses llama.cpp internally)

**Architecture**:
```
┌─────────────────────────────────────┐
│         Application                 │
│     (simple_inference.cpp)          │
└──────────────┬──────────────────────┘
               │ C API
               ▼
┌─────────────────────────────────────┐
│         mtiny-core                  │
│  api.cpp, model.cpp, context.cpp,   │
│  tensor.cpp, buffer.cpp             │
└──────────────┬──────────────────────┘
               │ Backend Interface
               ▼
┌─────────────────────────────────────┐
│         mtiny-cpu (Vulkan)          │
│  cpu_backend.cpp, cpu_buffer.cpp,   │
│  cpu_shader.cpp, cpu_pipeline.cpp,  │
│  cpu_graph.cpp, cpu_descriptor_set  │
│  kernels/*.cpp (stubs)              │
└─────────────────────────────────────┘
```

---

## 🎯 Immediate Next Steps (Priority 1)

### 1. Implement Vulkan ShaderModule
**File**: `core/src/cpu/cpu_shader.cpp`

```cpp
// Load SPIR-V binary and create VkShaderModule
ShaderModule* CpuBackend::create_shader_module(const ShaderModuleDesc& desc) {
    auto* module = new CpuShaderModule();
    module->set_backend(this);
    // Load SPIR-V from desc.code (pointer) + desc.code_size
    // vkCreateShaderModule(device_, &create_info, nullptr, &module->shader_module_);
    return module;
}
```

### 2. Implement Vulkan Pipeline
**File**: `core/src/cpu/cpu_pipeline.cpp`

```cpp
// Create compute pipeline with descriptor set layout
Pipeline* CpuBackend::create_pipeline(const PipelineDesc& desc) {
    auto* pipeline = new CpuPipeline();
    pipeline->set_backend(this);
    // Create descriptor set layout from desc.layout
    // Create pipeline layout
    // Create compute pipeline with shader stage from desc.shader
    return pipeline;
}
```

### 3. Implement DescriptorSet
**File**: `core/src/cpu/cpu_descriptor_set.cpp`

```cpp
// Allocate VkDescriptorSet and write buffers/images
void CpuDescriptorSet::write_buffer(uint32_t binding, Buffer* buffer, size_t offset, size_t size) {
    // Get VkBuffer from CpuBuffer
    // vkUpdateDescriptorSets with VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
}
```

### 4. Implement ComputeGraph Dispatch
**File**: `core/src/cpu/cpu_backend.cpp` (dispatch method)

```cpp
Error CpuBackend::dispatch(Pipeline* pipeline, DescriptorSet* descriptors, const uint32_t workgroups[3]) {
    // Allocate command buffer from pool
    // vkCmdBindPipeline(compute)
    // vkCmdBindDescriptorSets
    // vkCmdDispatch(workgroups[0], workgroups[1], workgroups[2])
    // Submit to queue
    return Error::SUCCESS;
}
```

---

## 🔬 Kernel Implementation (Priority 2)

For each kernel in `core/src/cpu/kernels/*.cpp`:

### Pattern:
```cpp
// matmul.cpp
namespace mtiny {
namespace ops {

void matmul(Tensor& out, const Tensor& a, const Tensor& b, bool trans_a, bool trans_b) {
    // 1. Get backend from tensor
    // 2. Get/create shader module (load SPIR-V)
    // 3. Get/create pipeline
    // 4. Create descriptor set with a, b, out buffers
    // 5. Create compute graph
    // 6. graph->add_dispatch(pipeline, descriptors, workgroups)
    // 7. graph->execute()
    // 8. backend->wait_idle()
}

} // namespace ops
} // namespace mtiny
```

### Shaders to Compile (already written in `core/src/cpu/shaders/`):
- `matmul.comp.glsl` ✅
- `attention_qkv.comp.glsl` ✅
- `attention_scores.comp.glsl` ✅
- `attention_softmax.comp.glsl` ✅
- `attention_output.comp.glsl` ✅
- `rope.comp.glsl` ✅
- `rmsnorm.comp.glsl` ✅
- `silu.comp.glsl` ✅
- `elementwise.comp.glsl` ✅

### Compile Shaders:
```bash
# Linux/macOS (add to CMake)
glslc -o shaders/matmul.spv shaders/matmul.comp.glsl

# Windows (manual)
C:\VulkanSDK\1.4.304.0\Bin\glslc.exe -o shaders/matmul.spv shaders/matmul.comp.glsl
```

---

## 🧠 Context Implementation (Priority 3)

**File**: `core/src/context.cpp`

Replace stubs with actual kernel calls:

### `Context::forward()`
```cpp
bool Context::forward(const std::vector<int>& input_ids, int start_pos, int seq_len) {
    // 1. Embedding lookup: ops::gather(work_hidden_, token_embd_, input_ids)
    // 2. For each layer: layer_forward()
    // 3. Output norm: ops::rmsnorm(work_hidden_, work_hidden_, output_norm_)
    // 4. Output projection: ops::matmul(work_logits_, work_hidden_, output_)
    return true;
}
```

### `Context::layer_forward()`
```cpp
bool Context::layer_forward(int layer_idx, int start_pos, int seq_len) {
    const auto& layer = model_->layers()[layer_idx];
    
    // Attention block
    ops::rmsnorm(work_hidden_, work_hidden_, layer.attn_norm);  // Pre-norm
    ops::matmul(work_qkv_, work_hidden_, layer.q_proj);          // Q proj
    ops::matmul(work_qkv_ + offset, work_hidden_, layer.k_proj); // K proj
    ops::matmul(work_qkv_ + offset, work_hidden_, layer.v_proj); // V proj
    ops::rope(work_qkv_, start_pos);                             // RoPE
    ops::attention(work_attn_out_, work_qkv_, kv_cache_, layer_idx); // Attention
    ops::matmul(work_hidden_, work_attn_out_, layer.o_proj);     // Output proj
    ops::add(work_hidden_, work_hidden_, residual);              // Residual
    
    // FFN block
    ops::rmsnorm(work_ffn_, work_hidden_, layer.ffn_norm);       // Pre-norm
    ops::matmul(work_ffn_, work_ffn_, layer.gate_proj);          // Gate
    ops::matmul(work_ffn_ + offset, work_hidden_, layer.up_proj); // Up
    ops::silu(work_ffn_, work_ffn_);                             // SiLU
    ops::mul(work_ffn_, work_ffn_);                              // Gate * Up
    ops::matmul(work_hidden_, work_ffn_, layer.down_proj);       // Down
    ops::add(work_hidden_, work_hidden_, residual);              // Residual
    
    return true;
}
```

---

## 📦 Build Integration (Priority 4)

### CMake Shader Compilation
Add to `core/src/cpu/CMakeLists.txt`:

```cmake
# Cross-platform shader compilation
find_program(GLSLC glslc)
if(GLSLC)
    file(GLOB GLSL_SHADERS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp.glsl)
    foreach(shader ${GLSL_SHADERS})
        get_filename_component(shader_name ${shader} NAME_WE)
        add_custom_command(
            OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv
            COMMAND ${GLSLC} -o ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv ${shader}
            DEPENDS ${shader}
        )
        list(APPEND SPIRV_SHADERS ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv)
    endforeach()
    add_custom_target(compile_cpu_shaders DEPENDS ${SPIRV_SHADERS})
    add_dependencies(mtiny-cpu compile_cpu_shaders)
else()
    message(WARNING "glslc not found - shaders must be pre-compiled")
endif()
```

### Embed SPIR-V in Binary
```cpp
// In cpu_shader.cpp, load SPIR-V from embedded resource or file
static const uint32_t matmul_spv[] = {
    #include "shaders/matmul.spv.inc"
};
```

---

## 🧪 Testing Checklist

After each kernel implementation:

1. **Unit test**: Create minimal test for each op
2. **Integration**: Run `mtiny-simple.exe` with model
3. **Verify**: Compare output with llama.cpp reference
4. **Profile**: Measure latency vs llama.cpp CPU backend

---

## 📁 File Summary

| Priority | Files to Modify |
|----------|-----------------|
| 1 | `cpu_shader.cpp`, `cpu_pipeline.cpp`, `cpu_descriptor_set.cpp`, `cpu_backend.cpp` (dispatch) |
| 2 | `kernels/matmul.cpp`, `kernels/attention.cpp`, `kernels/norm.cpp`, `kernels/activation.cpp`, `kernels/elementwise.cpp` |
| 3 | `context.cpp` (forward, layer_forward, attention_forward, ffn_forward) |
| 4 | `core/src/cpu/CMakeLists.txt` (shader compilation) |

---

## 💡 Key Design Decisions

1. **Backend Abstraction**: CPU/Metal/Vulkan share same interface - good for future
2. **Vulkan Compute**: Using lavapipe for CPU, works on any OS with Vulkan SDK
3. **GLSL Shaders**: Pre-compiled to SPIR-V, embedded in binary
4. **Tensor/Buffer**: RAII with backend-specific implementations
5. **llama.cpp Integration**: Used for GGUF loading + tokenizer only (not inference)

---

## 🚀 Quick Win: Test Current Build

```powershell
cd C:\Users\kumar\MTiny-LLM
# Model already downloaded
.\build\examples\Release\mtiny-simple.exe tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf "Hello, MTiny-LLM!"
```

This currently works via llama.cpp's internal graph. Once kernels are implemented, it will use MTiny's Vulkan compute backend.