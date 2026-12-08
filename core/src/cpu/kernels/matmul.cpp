#include "mtiny/tensor.h"
#include "mtiny/backend.h"
#include "mtiny/cpu/cpu_backend.h"
#include "cpu_backend_impl.h"
#include <vector>
#include <cstdint>
#include <algorithm>  // for std::swap
#include <llama.h>  // for ggml_fp16_to_fp32, ggml_fp32_to_fp16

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

// CPU fallback for matmul
static void matmul_cpu_fallback(Tensor& out, const Tensor& a, const Tensor& b,
                                int B, int M, int K, int N, bool trans_a, bool trans_b) {
    printf("[MTiny] matmul_cpu_fallback: ENTRY a_dtype=%d b_dtype=%d out_dtype=%d B=%d trans_a=%d trans_b=%d\n",
           (int)a.dtype(), (int)b.dtype(), (int)out.dtype(), B, trans_a, trans_b);
    fflush(stdout);
    // Only handle B=1, non-transposed case for now
    if (B != 1 || trans_a || trans_b) {
        printf("[MTiny] matmul_cpu_fallback: early return B!=1 || trans\n");
        fflush(stdout);
        return;
    }

    // Extract dimensions from tensor shapes
    Shape a_shape = a.shape();
    Shape b_shape = b.shape();
    Shape out_shape = out.shape();

    // Squeeze trailing 1 dimensions
    auto squeeze_shape = [](Shape& s) {
        while (s.ndim > 2 && s[s.ndim - 1] == 1) {
            s.ndim--;
        }
    };
    squeeze_shape(a_shape);
    squeeze_shape(b_shape);
    squeeze_shape(out_shape);

    int a_ndim = a_shape.ndim;
    int b_ndim = b_shape.ndim;

    printf("[MTiny] matmul_cpu_fallback: a_ndim=%d b_ndim=%d out_ndim=%d\n", a_ndim, b_ndim, (int)out_shape.ndim);
    for (int i = 0; i < a_ndim; ++i) printf(" a[%d]=%lld", i, (long long)a_shape[i]);
    for (int i = 0; i < b_ndim; ++i) printf(" b[%d]=%lld", i, (long long)b_shape[i]);
    for (int i = 0; i < out_shape.ndim; ++i) printf(" out[%d]=%lld", i, (long long)out_shape[i]);
    printf("\n");
    fflush(stdout);

    if (a_ndim != 2 && a_ndim != 3) {
        printf("[MTiny] matmul_cpu_fallback: early return a_ndim!=2,3\n");
        fflush(stdout);
        return;
    }

    if (b_ndim != 2 && b_ndim != 3) {
        for (int i = 0; i < b_ndim; ++i) printf(" b[%d]=%lld", i, (long long)b_shape[i]);
        printf("\n");
        printf("[MTiny] matmul_cpu_fallback: early return b_ndim!=2,3\n");
        fflush(stdout);
        return;
    }

    if (a_ndim == 3) {
        B = a_shape[0];
        M = a_shape[1];
        K = a_shape[2];
    } else if (a_ndim == 2) {
        M = a_shape[0];
        K = a_shape[1];
    }

    // Weights are stored row-major as [N, K] = [out_features, in_features], so
    // the contraction is out[m, n] = sum_k a[m, k] * b[n, k]. Deriving N from
    // b_shape[1] is only correct when the weight happens to be square; for a
    // non-square weight such as attn_k.weight [256, 2048] it walks off the end
    // of the buffer.
    if (b_ndim == 2) {
        if (trans_b) {
            K = (int)b_shape[0];
            N = (int)b_shape[1];
        } else {
            N = (int)b_shape[0];
            K = (int)b_shape[1];
        }
    } else {  // b_ndim == 3: [B, N, K]
        N = (int)b_shape[1];
        K = (int)b_shape[2];
    }

    if (trans_a) std::swap(M, K);

    printf("[MTiny] matmul_cpu_fallback: M=%d K=%d N=%d\n", M, K, N);
    fflush(stdout);

    // Map tensors to host memory based on data type
    const void* a_mapped = a.map();
    const void* b_mapped = b.map();
    void* out_mapped = out.map();

    printf("[MTiny] matmul_cpu_fallback: a_mapped=%p b_mapped=%p out_mapped=%p\n", a_mapped, b_mapped, out_mapped);
    fflush(stdout);

    if (!a_mapped || !b_mapped || !out_mapped) {
        if (a_mapped) a.unmap();
        if (b_mapped) b.unmap();
        if (out_mapped) out.unmap();
        printf("[MTiny] matmul_cpu_fallback: early return map failed\n");
        fflush(stdout);
        return;
    }

    // Handle different data types
    if (a.dtype() == DataType::F16 && b.dtype() == DataType::F16 && out.dtype() == DataType::F32) {
        // F16 * F16 -> F32 (common case for output projection)
        printf("[MTiny] matmul_cpu_fallback: F16*F16->F32 M=%d K=%d N=%d\n", M, K, N);
        fflush(stdout);
        const ggml_fp16_t* a_data = static_cast<const ggml_fp16_t*>(a_mapped);
        const ggml_fp16_t* b_data = static_cast<const ggml_fp16_t*>(b_mapped);
        float* out_data = static_cast<float*>(out_mapped);

        for (int m = 0; m < M; ++m) {
            const ggml_fp16_t* a_row = a_data + (size_t)m * K;
            float* out_row = out_data + (size_t)m * N;
            for (int n = 0; n < N; ++n) {
                const ggml_fp16_t* b_row = b_data + (size_t)n * K;
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    sum += ggml_fp16_to_fp32(a_row[k]) * ggml_fp16_to_fp32(b_row[k]);
                }
                out_row[n] = sum;
            }
        }
    } else if (a.dtype() == DataType::F16 && b.dtype() == DataType::F16 && out.dtype() == DataType::F16) {
        // F16 * F16 -> F16
        const ggml_fp16_t* a_data = static_cast<const ggml_fp16_t*>(a_mapped);
        const ggml_fp16_t* b_data = static_cast<const ggml_fp16_t*>(b_mapped);
        ggml_fp16_t* out_data = static_cast<ggml_fp16_t*>(out_mapped);

        for (int m = 0; m < M; ++m) {
            const ggml_fp16_t* a_row = a_data + (size_t)m * K;
            ggml_fp16_t* out_row = out_data + (size_t)m * N;
            for (int n = 0; n < N; ++n) {
                const ggml_fp16_t* b_row = b_data + (size_t)n * K;
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    sum += ggml_fp16_to_fp32(a_row[k]) * ggml_fp16_to_fp32(b_row[k]);
                }
                out_row[n] = ggml_fp32_to_fp16(sum);
            }
        }
    } else if (a.dtype() == DataType::F32 && b.dtype() == DataType::F32 && out.dtype() == DataType::F32) {
        // F32 * F32 -> F32 (original implementation)
        const float* a_data = static_cast<const float*>(a_mapped);
        const float* b_data = static_cast<const float*>(b_mapped);
        float* out_data = static_cast<float*>(out_mapped);

        for (int m = 0; m < M; ++m) {
            const float* a_row = a_data + (size_t)m * K;
            float* out_row = out_data + (size_t)m * N;
            for (int n = 0; n < N; ++n) {
                const float* b_row = b_data + (size_t)n * K;
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    sum += a_row[k] * b_row[k];
                }
                out_row[n] = sum;
            }
        }
    } else {
        printf("[MTiny] matmul_cpu_fallback: unsupported dtype combination (a=%d, b=%d, out=%d)\n",
               (int)a.dtype(), (int)b.dtype(), (int)out.dtype());
        fflush(stdout);
    }

    a.unmap();
    b.unmap();
    out.unmap();
}

void matmul(Tensor& out, const Tensor& a, const Tensor& b, bool trans_a, bool trans_b) {
    printf("[MTiny] matmul: ENTRY_MARKER (out.dtype()=%d, out.dtype_raw()=%d, a.dtype()=%d, b.dtype()=%d, trans_a=%d, trans_b=%d)\n",
           (int)out.dtype(), (int)out.dtype_raw(), (int)a.dtype(), (int)b.dtype(), trans_a, trans_b);
    printf("[MTiny] matmul: out_shape ndim=%d numel=%lld, a_shape ndim=%d numel=%lld, b_shape ndim=%d numel=%lld\n",
           (int)out.shape().ndim, (long long)out.shape().numel(),
           (int)a.shape().ndim, (long long)a.shape().numel(),
           (int)b.shape().ndim, (long long)b.shape().numel());
    printf("[MTiny] matmul: out ptr=%p\n", &out);
    // Check if this is the output projection (out shape {1, vocab_size})
    if (out.shape().ndim == 2 && out.shape()[0] == 1 && out.shape()[1] > 1000) {
        printf("[MTiny] matmul: *** OUTPUT PROJECTION DETECTED *** out_ptr=%p\n", &out);
        fflush(stdout);
    }
    fflush(stdout);

    // CPU fallback for F16 tensors since Vulkan shader expects F32
    if (a.dtype() == DataType::F16 || b.dtype() == DataType::F16 || out.dtype() == DataType::F16) {
        printf("[MTiny] matmul: F16 tensors detected, using CPU fallback\n");
        fflush(stdout);
        matmul_cpu_fallback(out, a, b, 1, 0, 0, 0, trans_a, trans_b);  // Will extract dims inside
        return;
    }

    Backend* backend = out.backend();
    if (!backend) {
        printf("[MTiny] matmul: no backend\n");
        fflush(stdout);
        return;
    }

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) {
        printf("[MTiny] matmul: not CpuBackend\n");
        fflush(stdout);
        return;
    }

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) {
        printf("[MTiny] matmul: device is null\n");
        fflush(stdout);
        return;
    }
    printf("[MTiny] matmul: device OK\n");
    fflush(stdout);

    // Extract dimensions
    // a: [B, M, K] or [M, K] -> treat as B=1 if 2D
    // b: [B, K, N] or [K, N] -> treat as B=1 if 2D
    // out: [B, M, N] or [M, N]
    Shape a_shape = a.shape();
    Shape b_shape = b.shape();
    Shape out_shape = out.shape();

    int B = 1;
    int M, K, N;

    if (a_shape.ndim == 3) {
        B = a_shape[0];
        M = a_shape[1];
        K = a_shape[2];
    } else if (a_shape.ndim == 2) {
        M = a_shape[0];
        K = a_shape[1];
    } else {
        return; // Unsupported
    }

    if (b_shape.ndim == 3) {
        N = b_shape[1];
        K = b_shape[2];
    } else if (b_shape.ndim == 2) {
        // Weights are row-major [N, K]; trans_b means [K, N].
        if (trans_b) {
            K = b_shape[0];
            N = b_shape[1];
        } else {
            N = b_shape[0];
            K = b_shape[1];
        }
    } else {
        return; // Unsupported
    }

    // Validate dimensions
    if (trans_a) std::swap(M, K);

    // Calculate leading dimensions (row-major)
    int lda = trans_a ? M : K;
    int ldb = trans_b ? N : K;
    int ldc = N;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("matmul");
    if (spirv_code.empty()) {
        // Shader not compiled yet - fallback to CPU
        printf("[MTiny] matmul: SPIR-V not found, falling back to CPU\n");
        fflush(stdout);
        matmul_cpu_fallback(out, a, b, B, M, K, N, trans_a, trans_b);
        return;
    }
    printf("[MTiny] matmul: SPIR-V loaded (%zu words)\n", spirv_code.size());
    fflush(stdout);

    // Create shader module
    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) {
        printf("[MTiny] matmul: Failed to create shader module, falling back to CPU\n");
        fflush(stdout);
        matmul_cpu_fallback(out, a, b, B, M, K, N, trans_a, trans_b);
        return;
    }
    printf("[MTiny] matmul: Shader module created\n");
    fflush(stdout);

    // Create descriptor set layout (4 buffers: params, A, B, C)
    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input A
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Input B
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Output C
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
    pipeline_desc.workgroup_size[0] = 16;
    pipeline_desc.workgroup_size[1] = 16;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        printf("[MTiny] matmul: Failed to create pipeline, falling back to CPU\n");
        fflush(stdout);
        backend->destroy_shader_module(shader_module);
        matmul_cpu_fallback(out, a, b, B, M, K, N, trans_a, trans_b);
        return;
    }
    printf("[MTiny] matmul: Pipeline created\n");
    fflush(stdout);

    // Create descriptor set
    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        printf("[MTiny] matmul: Failed to create descriptor set, falling back to CPU\n");
        fflush(stdout);
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        matmul_cpu_fallback(out, a, b, B, M, K, N, trans_a, trans_b);
        return;
    }
    printf("[MTiny] matmul: Descriptor set created\n");
    fflush(stdout);

    // Create uniform buffer for params
    BufferDesc param_desc;
    param_desc.size = sizeof(MatmulParams);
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
    printf("[MTiny] matmul: Dispatching workgroups [%u, %u, %u]\n", workgroups[0], workgroups[1], workgroups[2]);
    fflush(stdout);
    Error err = backend->dispatch(pipeline, descriptor_set, workgroups);
    if (err != Error::SUCCESS) {
        printf("[MTiny] matmul: Dispatch failed (%d), falling back to CPU\n", (int)err);
        fflush(stdout);
        backend->destroy_buffer(param_buffer);
        backend->destroy_descriptor_set(descriptor_set);
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        matmul_cpu_fallback(out, a, b, B, M, K, N, trans_a, trans_b);
        return;
    }
    printf("[MTiny] matmul: Waiting idle\n");
    fflush(stdout);
    backend->wait_idle();
    printf("[MTiny] matmul: Done\n");
    fflush(stdout);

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