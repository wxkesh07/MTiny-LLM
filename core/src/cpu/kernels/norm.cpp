#include "mtiny/tensor.h"
#include "mtiny/backend.h"
#include "mtiny/cpu/cpu_backend.h"
#include "cpu_backend_impl.h"
#include <vector>
#include <cstdint>
#include <cmath>  // for sqrt

namespace mtiny {
namespace ops {

// Forward declarations for internal helper
namespace {
struct RMSNormParams {
    int32_t B = 1;
    int32_t S = 0;
    int32_t H = 0;
    float eps = 1e-6f;
    int32_t ldx = 0;
    int32_t ldy = 0;
    // Pad to 16-byte alignment
    int32_t _pad[2] = {0, 0};
};
} // anonymous namespace

void rms_norm(Tensor& out, const Tensor& in, const Tensor& weight, float eps) {
    printf("[MTiny] rms_norm: entry\n");
    fflush(stdout);
    Backend* backend = out.backend();
    if (!backend) {
        printf("[MTiny] rms_norm: no backend\n");
        fflush(stdout);
        return;
    }

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) {
        printf("[MTiny] rms_norm: not CpuBackend\n");
        fflush(stdout);
        return;
    }

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) {
        printf("[MTiny] rms_norm: device is null\n");
        fflush(stdout);
        return;
    }
    printf("[MTiny] rms_norm: device OK\n");
    fflush(stdout);

    // Extract dimensions
    // in: [B, S, H] or [S, H] (B=1 if 2D)
    // weight: [H]
    // out: [B, S, H] or [S, H]
    Shape in_shape = in.shape();
    Shape weight_shape = weight.shape();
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
        return; // Unsupported
    }

    // Validate weight shape
    if (weight_shape.ndim != 1 || weight_shape[0] != H) {
        return; // Weight must be [H]
    }

    // Leading dimensions (row-major)
    int ldx = H;
    int ldy = H;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("rmsnorm");
    if (spirv_code.empty()) {
        // Shader not compiled yet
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

    // Create descriptor set layout (4 buffers: params, input, weight, output)
    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Weight
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Output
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
    param_desc.size = sizeof(RMSNormParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    // Map and write params
    RMSNormParams params;
    params.B = B;
    params.S = S;
    params.H = H;
    params.eps = eps;
    params.ldx = ldx;
    params.ldy = ldy;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    // Bind buffers to descriptor set (use tensor offsets for sub-views)
    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, in.buffer(), in.offset(), in.bytes());
    descriptor_set->write_buffer(2, weight.buffer(), weight.offset(), weight.bytes());
    descriptor_set->write_buffer(3, out.buffer(), out.offset(), out.bytes());

    // Calculate workgroups: one workgroup per (B*S) element, 256 threads each
    uint32_t workgroups[3] = {
        static_cast<uint32_t>((B * S + 255) / 256),  // ceil(B*S / 256)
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