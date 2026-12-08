#pragma once

#include "mtiny/types.h"
#include "mtiny/tensor.h"
#include "mtiny/buffer.h"
#include <string>
#include <vector>
#include <functional>

namespace mtiny {

// Forward declarations
class Pipeline;
class DescriptorSet;
class ShaderModule;
class ComputeGraph;
class Backend;

// BufferPool is fully defined in buffer.h (already included above)

// ===== Enums first (before use) =====

enum class ShaderStageFlags : uint32_t {
    NONE = 0,
    VERTEX = 1 << 0,
    FRAGMENT = 1 << 1,
    COMPUTE = 1 << 2,
    ALL = 0xFFFFFFFF,
};

struct PushConstantRange {
    ShaderStageFlags stages = ShaderStageFlags::COMPUTE;
    uint32_t offset = 0;
    uint32_t size = 0;
};

enum class DescriptorType : uint8_t {
    UNIFORM_BUFFER = 0,
    STORAGE_BUFFER = 1,
    STORAGE_IMAGE = 2,
    SAMPLER = 3,
    COMBINED_IMAGE_SAMPLER = 4,
};

enum class PipelineStageFlags : uint32_t {
    NONE = 0,
    TOP = 1 << 0,
    COMPUTE = 1 << 1,
    TRANSFER = 1 << 2,
    HOST = 1 << 3,
    ALL = 0xFFFFFFFF,
};

// ===== Descriptors =====

struct PipelineLayoutDesc {
    struct Binding {
        enum Type { UNIFORM_BUFFER, STORAGE_BUFFER, STORAGE_IMAGE, SAMPLER } type;
        uint32_t binding = 0;
        uint32_t count = 1;
        ShaderStageFlags stages = ShaderStageFlags::COMPUTE;
    };
    std::vector<Binding> bindings;
    std::vector<PushConstantRange> push_constants;
};

struct ShaderModuleDesc {
    const void* code = nullptr;
    size_t code_size = 0;
    ShaderStageFlags stage = ShaderStageFlags::COMPUTE;
    const char* entry_point = "main";
};

struct SpecializationConstants {
    struct Constant {
        uint32_t constant_id = 0;
        uint32_t offset = 0;
        uint32_t size = 0;
    };
    std::vector<Constant> constants;
    std::vector<uint8_t> data;
};

struct PipelineDesc {
    ShaderModule* shader = nullptr;
    PipelineLayoutDesc layout;
    uint32_t workgroup_size[3] = {1, 1, 1};
    SpecializationConstants* specialization = nullptr;
};

struct DescriptorSetLayoutDesc {
    struct Binding {
        uint32_t binding = 0;
        DescriptorType type = DescriptorType::STORAGE_BUFFER;
        uint32_t count = 1;
    };
    std::vector<Binding> bindings;
};

// ===== Abstract interfaces =====

class ShaderModule {
public:
    virtual ~ShaderModule() = default;
    virtual Backend* backend() const = 0;
};

class Pipeline {
public:
    virtual ~Pipeline() = default;
    virtual Backend* backend() const = 0;
};

class DescriptorSet {
public:
    virtual ~DescriptorSet() = default;
    virtual void write_buffer(uint32_t binding, const Buffer* buffer, size_t offset, size_t size) = 0;
    virtual void write_image(uint32_t binding, void* image_view, void* sampler) = 0;
};

class ComputeGraph {
public:
    virtual ~ComputeGraph() = default;
    virtual void add_dispatch(Pipeline* pipeline, DescriptorSet* descriptors,
                              const uint32_t workgroups[3]) = 0;
    virtual void add_barrier(PipelineStageFlags src, PipelineStageFlags dst) = 0;
    virtual void add_copy(Buffer* dst, Buffer* src, size_t size) = 0;
    virtual Error execute() = 0;
};

// ===== Main Backend interface =====

class Backend {
public:
    virtual ~Backend() = default;

    // Lifecycle
    virtual Error initialize(const DeviceProperties* preferred = nullptr) = 0;
    virtual void shutdown() = 0;
    virtual bool is_initialized() const = 0;

    // Device info
    virtual DeviceProperties get_properties() const = 0;
    virtual MemoryProperties get_memory_properties() const = 0;
    virtual BackendType type() const = 0;

    // Memory management
    virtual Buffer* create_buffer(const BufferDesc& desc) = 0;
    virtual void destroy_buffer(Buffer* buffer) = 0;
    virtual BufferPool* create_pool() = 0;

    // Tensor allocation
    virtual Tensor create_tensor(const Shape& shape, DataType dtype, MemoryType mem_type = MemoryType::DEVICE) = 0;

    // Shader/Pipeline
    virtual ShaderModule* create_shader_module(const ShaderModuleDesc& desc) = 0;
    virtual void destroy_shader_module(ShaderModule* module) = 0;
    virtual Pipeline* create_pipeline(const PipelineDesc& desc) = 0;
    virtual void destroy_pipeline(Pipeline* pipeline) = 0;
    virtual DescriptorSet* create_descriptor_set(const DescriptorSetLayoutDesc& layout) = 0;
    virtual void destroy_descriptor_set(DescriptorSet* set) = 0;

    // Compute graph (for fused ops)
    virtual ComputeGraph* create_compute_graph() = 0;
    virtual void destroy_compute_graph(ComputeGraph* graph) = 0;

    // Direct dispatch (simple)
    virtual Error dispatch(Pipeline* pipeline, DescriptorSet* descriptors,
                           const uint32_t workgroups[3]) = 0;

    // Synchronization
    virtual void barrier(PipelineStageFlags src, PipelineStageFlags dst) = 0;
    virtual void wait_idle() = 0;
    virtual Error wait_fence(void* fence, uint64_t timeout_ns = UINT64_MAX) = 0;

    // Copy operations
    virtual void copy_buffer(Buffer* dst, Buffer* src, size_t size,
                             size_t dst_offset = 0, size_t src_offset = 0) = 0;
    virtual void copy_buffer_to_host(void* dst, const Buffer* src, size_t size, size_t offset = 0) = 0;
    virtual void copy_host_to_buffer(Buffer* dst, const void* src, size_t size, size_t offset = 0) = 0;

    // Quantization helpers (backend-optimized)
    virtual Tensor quantize_q4_0(const Tensor& src) = 0;
    virtual Tensor quantize_q4_k(const Tensor& src) = 0;
    virtual Tensor quantize_q8_0(const Tensor& src) = 0;
    virtual Tensor dequantize(const Tensor& src) = 0;

    // Debug/marking
    virtual void set_object_name(void* object, const char* name) = 0;
    virtual void begin_debug_label(const char* name) = 0;
    virtual void end_debug_label() = 0;

    // Buffer mapping (for CPU access)
    virtual void* map_buffer(Buffer* buffer, size_t offset, size_t size) = 0;
    virtual void unmap_buffer(Buffer* buffer) = 0;
};

// Factory function
Backend* create_backend(BackendType type);
std::vector<BackendType> enumerate_backends();

} // namespace mtiny