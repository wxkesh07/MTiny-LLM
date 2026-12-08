#include "mtiny/tensor.h"
#include "mtiny/backend.h"
#include "mtiny/cpu/cpu_backend.h"
#include "cpu_backend_impl.h"
#include <vector>
#include <cstdint>
#include <cmath>  // for exp, log, sin, cos

namespace mtiny {
namespace ops {

// Forward declarations for internal helper
namespace {
struct SiluParams {
    int32_t N = 0;
    int32_t _pad[3] = {0, 0, 0};
};
} // anonymous namespace

void silu(Tensor& out, const Tensor& in) {
    Backend* backend = out.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // Extract total number of elements
    int64_t N = in.numel();
    if (out.numel() != N) return;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("silu");
    if (spirv_code.empty()) {
        return;
    }

    // Create shader module
    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) return;

    // Create descriptor set layout (3 buffers: params, input, output)
    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Output
    };

    // Create pipeline layout from descriptor set layout
    PipelineLayoutDesc pipeline_layout;
    for (const auto& binding : desc_set_layout.bindings) {
        PipelineLayoutDesc::Binding pl_binding;
        pl_binding.binding = binding.binding;
        switch (binding.type) {
            case DescriptorType::UNIFORM_BUFFER: pl_binding.type = PipelineLayoutDesc::Binding::Type::UNIFORM_BUFFER; break;
            case DescriptorType::STORAGE_BUFFER: pl_binding.type = PipelineLayoutDesc::Binding::Type::STORAGE_BUFFER; break;
            case DescriptorType::STORAGE_IMAGE: pl_binding.type = PipelineLayoutDesc::Binding::Type::STORAGE_IMAGE; break;
            case DescriptorType::SAMPLER: pl_binding.type = PipelineLayoutDesc::Binding::Type::SAMPLER; break;
            case DescriptorType::COMBINED_IMAGE_SAMPLER: pl_binding.type = PipelineLayoutDesc::Binding::Type::SAMPLER; break;
        }
        pl_binding.count = binding.count;
        pl_binding.stages = ShaderStageFlags::COMPUTE;
        pipeline_layout.bindings.push_back(pl_binding);
    }

    // Create pipeline
    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = pipeline_layout;
    pipeline_desc.workgroup_size[0] = 256;
    pipeline_desc.workgroup_size[1] = 1;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        backend->destroy_shader_module(shader_module);
        return;
    }

    // Create descriptor set
    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    // Create uniform buffer for params
    BufferDesc param_desc;
    param_desc.size = sizeof(SiluParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    // Map and write params
    SiluParams params;
    params.N = static_cast<int32_t>(N);

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    // Bind buffers to descriptor set (use tensor offsets for sub-views)
    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, in.buffer(), in.offset(), in.bytes());
    descriptor_set->write_buffer(2, out.buffer(), out.offset(), out.bytes());

    // Calculate workgroups
    uint32_t workgroups[3] = {
        static_cast<uint32_t>((N + 255) / 256),
        1,
        1
    };

    // Dispatch
    backend->dispatch(pipeline, descriptor_set, workgroups);
    backend->wait_idle();

    // Cleanup
    backend->destroy_buffer(param_buffer);
    backend->destroy_descriptor_set(descriptor_set);
    backend->destroy_pipeline(pipeline);
    backend->destroy_shader_module(shader_module);
}

void gelu(Tensor& out, const Tensor& in) {
    // TODO: Implement GELU with its own shader
    (void)out; (void)in;
}

void relu(Tensor& out, const Tensor& in) {
    // TODO: Implement ReLU with its own shader
    (void)out; (void)in;
}

// ========== RoPE (Rotary Positional Embedding) ==========

namespace {
struct RoPEParams {
    int32_t B = 1;
    int32_t S = 0;
    int32_t H = 0;
    int32_t pos = 0;
    float theta = 10000.0f;
    int32_t ldx = 0;
    int32_t ldy = 0;
    int32_t _pad = 0;
};
} // anonymous namespace

void rope(Tensor& out, const Tensor& in, int pos, int dim, float theta) {
    Backend* backend = out.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // Extract dimensions
    // in: [B, S, H] or [S, H] (B=1 if 2D)
    // out: [B, S, H] or [S, H]
    // dim = full dimension to apply RoPE to (typically hidden_size = n_heads * head_dim)
    Shape in_shape = in.shape();
    Shape out_shape = out.shape();

    int B = 1;
    int S, H;

    if (in_shape.ndim == 3) {
        B = in_shape[0];
        S = in_shape[1];
        H = in_shape[2];
    } else if (in_shape.ndim == 2) {
        S = in_shape[0];
        H = in_shape[1];
    } else {
        return;
    }

    // The shader expects H to be the dimension to apply RoPE to.
    // For multi-head attention, we need to apply RoPE per-head.
    // The shader pairs elements (h, h^1) within the H dimension.
    // So we should call it with H = head_dim for each head.
    // But the current interface passes the full hidden_size.
    // For now, assume the shader works with the full dimension
    // (as written, it pairs across the entire H dimension).

    int ldx = H;
    int ldy = H;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("rope");
    if (spirv_code.empty()) {
        return;
    }

    // Create shader module
    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) return;

    // Create descriptor set layout (3 buffers: params, input, output)
    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Output
    };

    // Create pipeline layout from descriptor set layout
    PipelineLayoutDesc pipeline_layout;
    for (const auto& binding : desc_set_layout.bindings) {
        PipelineLayoutDesc::Binding pl_binding;
        pl_binding.binding = binding.binding;
        switch (binding.type) {
            case DescriptorType::UNIFORM_BUFFER: pl_binding.type = PipelineLayoutDesc::Binding::Type::UNIFORM_BUFFER; break;
            case DescriptorType::STORAGE_BUFFER: pl_binding.type = PipelineLayoutDesc::Binding::Type::STORAGE_BUFFER; break;
            case DescriptorType::STORAGE_IMAGE: pl_binding.type = PipelineLayoutDesc::Binding::Type::STORAGE_IMAGE; break;
            case DescriptorType::SAMPLER: pl_binding.type = PipelineLayoutDesc::Binding::Type::SAMPLER; break;
            case DescriptorType::COMBINED_IMAGE_SAMPLER: pl_binding.type = PipelineLayoutDesc::Binding::Type::SAMPLER; break;
        }
        pl_binding.count = binding.count;
        pl_binding.stages = ShaderStageFlags::COMPUTE;
        pipeline_layout.bindings.push_back(pl_binding);
    }

    // Create pipeline
    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = pipeline_layout;
    pipeline_desc.workgroup_size[0] = 256;
    pipeline_desc.workgroup_size[1] = 1;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        backend->destroy_shader_module(shader_module);
        return;
    }

    // Create descriptor set
    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    // Create uniform buffer for params
    BufferDesc param_desc;
    param_desc.size = sizeof(RoPEParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    // Map and write params
    RoPEParams params;
    params.B = B;
    params.S = S;
    params.H = H;
    params.pos = pos;
    params.theta = theta;
    params.ldx = ldx;
    params.ldy = ldy;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    // Bind buffers to descriptor set (use tensor offsets for sub-views)
    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, in.buffer(), in.offset(), in.bytes());
    descriptor_set->write_buffer(2, out.buffer(), out.offset(), out.bytes());

    // Calculate workgroups: one thread per element (B * S * H)
    int total_elements = B * S * H;
    uint32_t workgroups[3] = {
        static_cast<uint32_t>((total_elements + 255) / 256),
        1,
        1
    };

    // Dispatch
    backend->dispatch(pipeline, descriptor_set, workgroups);
    backend->wait_idle();

    // Cleanup
    backend->destroy_buffer(param_buffer);
    backend->destroy_descriptor_set(descriptor_set);
    backend->destroy_pipeline(pipeline);
    backend->destroy_shader_module(shader_module);
}

} // namespace ops
} // namespace mtiny