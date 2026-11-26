#include "mtiny/tensor.h"
#include "mtiny/backend.h"
#include "mtiny/cpu/cpu_backend.h"
#include "cpu_backend_impl.h"
#include <vector>
#include <cstdint>
#include <algorithm>  // for std::swap

namespace mtiny {
namespace ops {

// Forward declarations for internal helper
namespace {
struct MatmulParams {
    int32_t B = 1;
    int32_t M = 0;
    int32_t K = 0;
    int32_t N = 0;
    int32_t lda = 0;
    int32_t ldb = 0;
    int32_t ldc = 0;
    int32_t trans_a = 0;
    int32_t trans_b = 0;
    // Pad to 16-byte alignment for uniform buffer
    int32_t _pad[2] = {0, 0};
};
} // anonymous namespace

void matmul(Tensor& out, const Tensor& a, const Tensor& b, bool trans_a, bool trans_b) {
    Backend* backend = out.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // Extract dimensions
    // a: [B, M, K] or [M, K] -> treat as B=1 if 2D
    // b: [B, K, N] or [K, N] -> treat as B=1 if 2D
    // out: [B, M, N] or [M, N]
    Shape a_shape = a.shape();
    Shape b_shape = b.shape();
    Shape out_shape = out.shape();

    int B = 1;
    int M, K, N;

    if (a_shape.rank() == 3) {
        B = a_shape[0];
        M = a_shape[1];
        K = a_shape[2];
    } else if (a_shape.rank() == 2) {
        M = a_shape[0];
        K = a_shape[1];
    } else {
        return; // Unsupported
    }

    if (b_shape.rank() == 3) {
        N = b_shape[2];
    } else if (b_shape.rank() == 2) {
        N = b_shape[1];
    } else {
        return; // Unsupported
    }

    // Validate dimensions
    if (trans_a) std::swap(M, K);
    if (trans_b) std::swap(K, N);

    // Calculate leading dimensions (row-major)
    int lda = trans_a ? M : K;
    int ldb = trans_b ? K : N;
    int ldc = N;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("matmul");
    if (spirv_code.empty()) {
        // Shader not compiled yet - fallback or error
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

    // Create descriptor set layout (4 buffers: params, A, B, C)
    DescriptorSetLayoutDesc layout_desc;
    layout_desc.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input A
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Input B
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Output C
    };

    // Create pipeline
    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = layout_desc;
    pipeline_desc.workgroup_size[0] = 16;
    pipeline_desc.workgroup_size[1] = 16;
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
    param_desc.size = sizeof(MatmulParams);
    param_desc.usage = BufferUsage::UNIFORM;
    param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    // Map and write params
    MatmulParams params;
    params.B = B;
    params.M = M;
    params.K = K;
    params.N = N;
    params.lda = lda;
    params.ldb = ldb;
    params.ldc = ldc;
    params.trans_a = trans_a ? 1 : 0;
    params.trans_b = trans_b ? 1 : 0;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    // Bind buffers to descriptor set (use tensor offsets for sub-views)
    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, a.buffer(), a.offset(), a.bytes());
    descriptor_set->write_buffer(2, b.buffer(), b.offset(), b.bytes());
    descriptor_set->write_buffer(3, out.buffer(), out.offset(), out.bytes());

    // Calculate workgroups
    uint32_t workgroups[3] = {
        static_cast<uint32_t>((N + 15) / 16),
        static_cast<uint32_t>((M + 15) / 16),
        static_cast<uint32_t>(B)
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

void batched_matmul(Tensor& out, const Tensor& a, const Tensor& b) {
    // For now, delegate to matmul with batched shapes
    // The matmul implementation already handles B dimension
    matmul(out, a, b, false, false);
}

} // namespace ops
} // namespace mtiny