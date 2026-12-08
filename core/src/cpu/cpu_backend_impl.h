#pragma once

#include "mtiny/backend.h"
#include "mtiny/buffer.h"
#include <vulkan/vulkan.h>
#include <vector>
#include <memory>
#include <cstring>
#include <array>

namespace mtiny {

// Forward declaration for shader module helper
VkShaderModule create_shader_module_impl(VkDevice device, const uint32_t* code, size_t code_size);

// CPU Backend implementation using Vulkan compute (lavapipe)
class CpuBackend : public Backend {
public:
    CpuBackend() = default;
    ~CpuBackend() override { shutdown(); }

    Error initialize(const DeviceProperties* preferred) override;
    void shutdown() override;
    bool is_initialized() const override;

    DeviceProperties get_properties() const override;
    MemoryProperties get_memory_properties() const override;
    BackendType type() const override { return BackendType::CPU; }

    // Buffer management
    Buffer* create_buffer(const BufferDesc& desc) override;
    void destroy_buffer(Buffer* buffer) override;
    BufferPool* create_pool() override;

    Tensor create_tensor(const Shape& shape, DataType dtype, MemoryType mem_type) override;

    // Shader/Pipeline
    ShaderModule* create_shader_module(const ShaderModuleDesc& desc) override;
    void destroy_shader_module(ShaderModule* module) override;
    Pipeline* create_pipeline(const PipelineDesc& desc) override;
    void destroy_pipeline(Pipeline* pipeline) override;
    DescriptorSet* create_descriptor_set(const DescriptorSetLayoutDesc& layout) override;
    void destroy_descriptor_set(DescriptorSet* set) override;

    ComputeGraph* create_compute_graph() override;
    void destroy_compute_graph(ComputeGraph* graph) override;

    Error dispatch(Pipeline* pipeline, DescriptorSet* descriptors,
                   const uint32_t workgroups[3]) override;

    void barrier(PipelineStageFlags src, PipelineStageFlags dst) override;
    void wait_idle() override;
    Error wait_fence(void* fence, uint64_t timeout_ns) override;

    void copy_buffer(Buffer* dst, Buffer* src, size_t size,
                     size_t dst_offset = 0, size_t src_offset = 0) override;
    void copy_buffer_to_host(void* dst, const Buffer* src, size_t size, size_t offset) override;
    void copy_host_to_buffer(Buffer* dst, const void* src, size_t size, size_t offset) override;

    Tensor quantize_q4_0(const Tensor& src) override;
    Tensor quantize_q4_k(const Tensor& src) override;
    Tensor quantize_q8_0(const Tensor& src) override;
    Tensor dequantize(const Tensor& src) override;

    void set_object_name(void* object, const char* name) override;
    void begin_debug_label(const char* name) override;
    void end_debug_label() override;

    void* map_buffer(Buffer* buffer, size_t offset, size_t size) override;
    void unmap_buffer(Buffer* buffer) override;

public:
    // Public accessor for Vulkan device (needed by kernels)
    VkDevice device() const { return device_; }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_index_ = UINT32_MAX;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_properties_{};
    bool initialized_ = false;

    // Accessors for CpuBuffer
    friend class CpuBuffer;
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags properties) const {
        for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
            if ((type_filter & (1 << i)) &&
                (memory_properties_.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }
        return UINT32_MAX;
    }
};

// CPU Buffer implementation
class CpuBuffer : public Buffer {
public:
    CpuBuffer(Backend* backend, const BufferDesc& desc);
    ~CpuBuffer() override;

    void* map(size_t offset, size_t size) override;
    void unmap() override;

    void copy_from(Buffer* src, size_t src_offset, size_t dst_offset, size_t size) override;
    void copy_from_host(const void* src, size_t offset, size_t size) override;
    void copy_to_host(void* dst, size_t offset, size_t size) const override;

    void* handle() const { return reinterpret_cast<void*>(vk_buffer_); }
    VkBuffer vk_buffer() const { return vk_buffer_; }

private:
    std::unique_ptr<uint8_t[]> data_;
    VkBuffer vk_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory vk_memory_ = VK_NULL_HANDLE;

    friend class CpuDescriptorSet;
};

// CPU Shader Module
class CpuShaderModule : public ShaderModule {
public:
    Backend* backend() const override { return backend_; }
    void set_backend(Backend* b) { backend_ = b; }

    VkShaderModule shader_module() const { return shader_module_; }
    void set_shader_module(VkShaderModule module) { shader_module_ = module; }

private:
    Backend* backend_ = nullptr;
    VkShaderModule shader_module_ = VK_NULL_HANDLE;
};

// CPU Pipeline
class CpuPipeline : public Pipeline {
public:
    Backend* backend() const override { return backend_; }
    void set_backend(Backend* b) { backend_ = b; }

    VkPipeline pipeline() const { return pipeline_; }
    void set_pipeline(VkPipeline p) { pipeline_ = p; }

    VkPipelineLayout pipeline_layout() const { return pipeline_layout_; }
    void set_pipeline_layout(VkPipelineLayout layout) { pipeline_layout_ = layout; }

    VkDescriptorSetLayout descriptor_set_layout() const { return descriptor_set_layout_; }
    void set_descriptor_set_layout(VkDescriptorSetLayout layout) { descriptor_set_layout_ = layout; }

private:
    Backend* backend_ = nullptr;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layout_ = VK_NULL_HANDLE;
};

// CPU Descriptor Set
class CpuDescriptorSet : public DescriptorSet {
public:
    void write_buffer(uint32_t binding, const Buffer* buffer, size_t offset, size_t size) override;
    void write_image(uint32_t binding, void* image_view, void* sampler) override;

    VkDescriptorSet descriptor_set() const { return descriptor_set_; }
    void set_descriptor_set(VkDescriptorSet set) { descriptor_set_ = set; }

    VkDescriptorSetLayout layout() const { return layout_; }
    void set_layout(VkDescriptorSetLayout l) { layout_ = l; }

    const std::vector<VkDescriptorBufferInfo>& buffer_infos() const { return buffer_infos_; }

private:
    VkDescriptorSet descriptor_set_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorBufferInfo> buffer_infos_;

    friend class CpuBackend;
};

// CPU Compute Graph
class CpuComputeGraph : public ComputeGraph {
public:
    struct DispatchCmd {
        Pipeline* pipeline = nullptr;
        DescriptorSet* descriptors = nullptr;
        uint32_t workgroups[3] = {1, 1, 1};
    };
    struct BarrierCmd {
        PipelineStageFlags src = PipelineStageFlags::NONE;
        PipelineStageFlags dst = PipelineStageFlags::NONE;
    };
    struct CopyCmd {
        Buffer* dst = nullptr;
        Buffer* src = nullptr;
        size_t size = 0;
    };

    enum class CmdType { Dispatch, Barrier, Copy };

    // Store commands in separate vectors to avoid union issues
    struct Command {
        CmdType type = CmdType::Dispatch;
        DispatchCmd dispatch;
        BarrierCmd barrier;
        CopyCmd copy;
    };
    std::vector<Command> commands_;

    void add_dispatch(Pipeline* pipeline, DescriptorSet* descriptors,
                      const uint32_t workgroups[3]) override;
    void add_barrier(PipelineStageFlags src, PipelineStageFlags dst) override;
    void add_copy(Buffer* dst, Buffer* src, size_t size) override;
    Error execute() override;
};

// Helper to load SPIR-V binary from embedded resource or file
// In a full implementation, this would embed SPIR-V as byte arrays
// For now, we load from the build directory where CMake puts compiled shaders
std::vector<uint32_t> load_spirv_binary(const std::string& shader_name, const std::string& build_dir = "");

} // namespace mtiny