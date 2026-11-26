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
    Backend* backend = out.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // Extract total number of elements
    int64_t N = a.numel();
    if (out.numel() != N) return;
    if (b.numel() != N) return;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("elementwise");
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

    // Create descriptor set layout (4 buffers: params, input A, input B, output)
    DescriptorSetLayoutDesc layout_desc;
    layout_desc.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input A
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Input B
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Output
    };

    // Create pipeline
    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = layout_desc;
    pipeline_desc.workgroup_size[0] = 256;
    pipeline_desc.workgroup_size[1] = 1;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        backend->destroy_shader_module(shader_module);
        return;
    }

    // Create descriptor set
    DescriptorSet* descriptor_set = backend->create_descriptor_set(layout_desc);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    // Create uniform buffer for params
    BufferDesc param_desc;
    param_desc.size = sizeof(ElementwiseParams);
    param_desc.usage = BufferUsage::UNIFORM;
    param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    // Map and write params
    ElementwiseParams params;
    params.N = static_cast<int32_t>(N);
    params.op = static_cast<int32_t>(op);

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    // Bind buffers to descriptor set (use tensor offsets for sub-views)
    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, a.buffer(), a.offset(), a.bytes());
    descriptor_set->write_buffer(2, b.buffer(), b.offset(), b.bytes());
    descriptor_set->write_buffer(3, out.buffer(), out.offset(), out.bytes());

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