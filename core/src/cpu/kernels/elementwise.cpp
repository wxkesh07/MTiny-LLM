#include "mtiny/tensor.h"
#include "mtiny/backend.h"
#include "mtiny/cpu/cpu_backend.h"
#include "cpu_backend_impl.h"
#include <vector>
#include <cstdint>

namespace mtiny {
namespace ops {

// Forward declarations for internal helper
namespace {
enum ElementwiseOp : int32_t {
    OP_ADD = 0,
    OP_MUL = 1,
    OP_COPY = 2,
};

struct ElementwiseParams {
    int32_t N = 0;
    int32_t op = 0;
    int32_t _pad[2] = {0, 0};
};
} // anonymous namespace

static void elementwise_dispatch(Tensor& out, const Tensor& a, const Tensor& b, ElementwiseOp op) {
    printf("[MTiny] elementwise_dispatch: entry op=%d\n", (int)op);
    fflush(stdout);
    Backend* backend = out.backend();
    if (!backend) {
        printf("[MTiny] elementwise_dispatch: no backend\n");
        fflush(stdout);
        return;
    }

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) {
        printf("[MTiny] elementwise_dispatch: not CpuBackend\n");
        fflush(stdout);
        return;
    }

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) {
        printf("[MTiny] elementwise_dispatch: device is null\n");
        fflush(stdout);
        return;
    }
    printf("[MTiny] elementwise_dispatch: device OK\n");
    fflush(stdout);

    // Extract total number of elements
    int64_t N = a.numel();
    if (out.numel() != N) return;
    if (b.numel() != N) return;

    // Load SPIR-V shader
    printf("[MTiny] elementwise_dispatch: loading SPIR-V\n");
    fflush(stdout);
    auto spirv_code = load_spirv_binary("elementwise");
    if (spirv_code.empty()) {
        printf("[MTiny] elementwise_dispatch: SPIR-V empty, returning\n");
        fflush(stdout);
        return;
    }
    printf("[MTiny] elementwise_dispatch: SPIR-V loaded (%zu words)\n", spirv_code.size());
    fflush(stdout);

    // Create shader module
    printf("[MTiny] elementwise_dispatch: creating shader module\n");
    fflush(stdout);
    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) {
        printf("[MTiny] elementwise_dispatch: shader module creation failed\n");
        fflush(stdout);
        return;
    }
    printf("[MTiny] elementwise_dispatch: shader module created\n");
    fflush(stdout);

    // Create descriptor set layout (4 buffers: params, input A, input B, output)
    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input A
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Input B
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Output
    };

    // Create pipeline layout from descriptor set layout
    printf("[MTiny] elementwise_dispatch: creating pipeline layout\n");
    fflush(stdout);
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
    printf("[MTiny] elementwise_dispatch: creating pipeline\n");
    fflush(stdout);
    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = pipeline_layout;
    pipeline_desc.workgroup_size[0] = 256;
    pipeline_desc.workgroup_size[1] = 1;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        printf("[MTiny] elementwise_dispatch: pipeline creation failed\n");
        fflush(stdout);
        backend->destroy_shader_module(shader_module);
        return;
    }
    printf("[MTiny] elementwise_dispatch: pipeline created\n");
    fflush(stdout);

    // Create descriptor set
    printf("[MTiny] elementwise_dispatch: creating descriptor set\n");
    fflush(stdout);
    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        printf("[MTiny] elementwise_dispatch: descriptor set creation failed\n");
        fflush(stdout);
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }
    printf("[MTiny] elementwise_dispatch: descriptor set created\n");
    fflush(stdout);

    // Create uniform buffer for params
    printf("[MTiny] elementwise_dispatch: creating param buffer\n");
    fflush(stdout);
    BufferDesc param_desc;
    param_desc.size = sizeof(ElementwiseParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    // Map and write params
    printf("[MTiny] elementwise_dispatch: writing params\n");
    fflush(stdout);
    ElementwiseParams params;
    params.N = static_cast<int32_t>(N);
    params.op = static_cast<int32_t>(op);

    param_buffer->copy_from_host(&params, 0, sizeof(params));
    printf("[MTiny] elementwise_dispatch: params written\n");
    fflush(stdout);

    // Bind buffers to descriptor set (use tensor offsets for sub-views)
    printf("[MTiny] elementwise_dispatch: binding buffers\n");
    fflush(stdout);
    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, a.buffer(), a.offset(), a.bytes());
    descriptor_set->write_buffer(2, b.buffer(), b.offset(), b.bytes());
    descriptor_set->write_buffer(3, out.buffer(), out.offset(), out.bytes());
    printf("[MTiny] elementwise_dispatch: buffers bound\n");
    fflush(stdout);

    // Calculate workgroups
    uint32_t workgroups[3] = {
        static_cast<uint32_t>((N + 255) / 256),
        1,
        1
    };
    printf("[MTiny] elementwise_dispatch: workgroups [%u, %u, %u]\n", workgroups[0], workgroups[1], workgroups[2]);
    fflush(stdout);

    // Dispatch
    printf("[MTiny] elementwise_dispatch: dispatching\n");
    fflush(stdout);
    backend->dispatch(pipeline, descriptor_set, workgroups);
    printf("[MTiny] elementwise_dispatch: dispatch returned\n");
    fflush(stdout);
    backend->wait_idle();
    printf("[MTiny] elementwise_dispatch: wait_idle returned\n");
    fflush(stdout);

    // Cleanup
    printf("[MTiny] elementwise_dispatch: cleanup start, param_buffer=%p\n", param_buffer);
    fflush(stdout);
    printf("[MTiny] elementwise_dispatch: destroying param_buffer\n");
    fflush(stdout);
    backend->destroy_buffer(param_buffer);
    printf("[MTiny] elementwise_dispatch: destroy_buffer done\n");
    fflush(stdout);
    printf("[MTiny] elementwise_dispatch: destroying descriptor_set\n");
    fflush(stdout);
    backend->destroy_descriptor_set(descriptor_set);
    printf("[MTiny] elementwise_dispatch: destroy_descriptor_set done\n");
    fflush(stdout);
    printf("[MTiny] elementwise_dispatch: destroying pipeline\n");
    fflush(stdout);
    backend->destroy_pipeline(pipeline);
    printf("[MTiny] elementwise_dispatch: destroy_pipeline done\n");
    fflush(stdout);
    printf("[MTiny] elementwise_dispatch: destroying shader_module\n");
    fflush(stdout);
    backend->destroy_shader_module(shader_module);
    printf("[MTiny] elementwise_dispatch: destroy_shader_module done\n");
    fflush(stdout);
}

void add(Tensor& out, const Tensor& a, const Tensor& b) {
    elementwise_dispatch(out, a, b, OP_ADD);
}

void mul(Tensor& out, const Tensor& a, const Tensor& b) {
    elementwise_dispatch(out, a, b, OP_MUL);
}

void copy(Tensor& dst, const Tensor& src) {
    elementwise_dispatch(dst, src, src, OP_COPY);
}

void transpose(Tensor& dst, const Tensor& src, int dim0, int dim1) {
    // TODO: Implement transpose with its own shader
    (void)dst; (void)src; (void)dim0; (void)dim1;
}

void contiguous(Tensor& dst, const Tensor& src) {
    // For now, just copy
    copy(dst, src);
}

} // namespace ops
} // namespace mtiny