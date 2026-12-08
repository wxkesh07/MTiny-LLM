#include "mtiny/tensor.h"
#include "mtiny/backend.h"
#include "mtiny/cpu/cpu_backend.h"
#include "cpu_backend_impl.h"
#include <vector>
#include <cstdint>
#include <cmath>  // for sqrt

namespace mtiny {
namespace ops {

// ========== attention_qkv (QKV projection) ==========

namespace {
struct AttentionQKVParams {
    int32_t B = 1;
    int32_t S = 0;
    int32_t H = 0;
    int32_t ldx = 0;
    int32_t ldqkv = 0;
    int32_t _pad[2] = {0, 0};
};
} // anonymous namespace

void attention_qkv(Tensor& qkv, const Tensor& x, const Tensor& weight) {
    Backend* backend = qkv.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // Extract dimensions
    // x: [B, S, H] or [S, H]
    // weight: [H, H*3] (q, k, v concatenated)
    // qkv: [B, S, H*3] or [S, H*3]
    Shape x_shape = x.shape();
    Shape qkv_shape = qkv.shape();

    int B = 1;
    int S, H;

    if (x_shape.ndim == 3) {
        B = x_shape[0];
        S = x_shape[1];
        H = x_shape[2];
    } else if (x_shape.ndim == 2) {
        S = x_shape[0];
        H = x_shape[1];
    } else {
        return;
    }

    int ldx = H;
    int ldqkv = H * 3;

    // Load SPIR-V shader
    auto spirv_code = load_spirv_binary("attention_qkv");
    if (spirv_code.empty()) return;

    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) return;

    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Input x
        {2, DescriptorType::STORAGE_BUFFER, 1},   // Weight
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Output qkv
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

    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    BufferDesc param_desc;
    param_desc.size = sizeof(AttentionQKVParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    AttentionQKVParams params;
    params.B = B;
    params.S = S;
    params.H = H;
    params.ldx = ldx;
    params.ldqkv = ldqkv;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, x.buffer(), x.offset(), x.bytes());
    descriptor_set->write_buffer(2, weight.buffer(), weight.offset(), weight.bytes());
    descriptor_set->write_buffer(3, qkv.buffer(), qkv.offset(), qkv.bytes());

    int total = B * S * H * 3;
    uint32_t workgroups[3] = {
        static_cast<uint32_t>((total + 255) / 256),
        1,
        1
    };

    backend->dispatch(pipeline, descriptor_set, workgroups);
    backend->wait_idle();

    backend->destroy_buffer(param_buffer);
    backend->destroy_descriptor_set(descriptor_set);
    backend->destroy_pipeline(pipeline);
    backend->destroy_shader_module(shader_module);
}

// ========== attention_scores ==========

namespace {
struct AttentionScoresParams {
    int32_t B = 1;
    int32_t S = 0;
    int32_t H = 0;
    float scale = 1.0f;
    int32_t ldq = 0;
    int32_t ldk = 0;
    int32_t lds = 0;
    int32_t _pad = 0;
};
} // anonymous namespace

void attention_scores(Tensor& scores, const Tensor& q, const Tensor& k, float scale) {
    Backend* backend = scores.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // q: [B, S, H], k: [B, S, H], scores: [B, S, S]
    Shape q_shape = q.shape();
    int B = q_shape.ndim == 3 ? q_shape[0] : 1;
    int S = q_shape.ndim == 3 ? q_shape[1] : q_shape[0];
    int H = q_shape[q_shape.ndim - 1];

    int ldq = H;
    int ldk = H;
    int lds = S;

    auto spirv_code = load_spirv_binary("attention_scores");
    if (spirv_code.empty()) return;

    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) return;

    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Q
        {2, DescriptorType::STORAGE_BUFFER, 1},   // K
        {3, DescriptorType::STORAGE_BUFFER, 1},   // Scores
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

    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = pipeline_layout;
    pipeline_desc.workgroup_size[0] = 16;
    pipeline_desc.workgroup_size[1] = 16;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        backend->destroy_shader_module(shader_module);
        return;
    }

    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    BufferDesc param_desc;
    param_desc.size = sizeof(AttentionScoresParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    AttentionScoresParams params;
    params.B = B;
    params.S = S;
    params.H = H;
    params.scale = scale;
    params.ldq = ldq;
    params.ldk = ldk;
    params.lds = lds;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, q.buffer(), q.offset(), q.bytes());
    descriptor_set->write_buffer(2, k.buffer(), k.offset(), k.bytes());
    descriptor_set->write_buffer(3, scores.buffer(), scores.offset(), scores.bytes());

    uint32_t workgroups[3] = {
        static_cast<uint32_t>((S + 15) / 16),
        static_cast<uint32_t>((S + 15) / 16),
        static_cast<uint32_t>(B)
    };

    backend->dispatch(pipeline, descriptor_set, workgroups);
    backend->wait_idle();

    backend->destroy_buffer(param_buffer);
    backend->destroy_descriptor_set(descriptor_set);
    backend->destroy_pipeline(pipeline);
    backend->destroy_shader_module(shader_module);
}

// ========== attention_softmax ==========

namespace {
struct AttentionSoftmaxParams {
    int32_t B = 1;
    int32_t S = 0;
    int32_t lds = 0;
    int32_t _pad[2] = {0, 0};
};
} // anonymous namespace

void attention_softmax(Tensor& out, const Tensor& scores, const Tensor* mask) {
    Backend* backend = out.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // scores: [B, S, S], out: [B, S, S] (in-place)
    Shape s_shape = scores.shape();
    int B = s_shape.ndim == 3 ? s_shape[0] : 1;
    int S = s_shape.ndim == 3 ? s_shape[1] : s_shape[0];
    int lds = S;

    auto spirv_code = load_spirv_binary("attention_softmax");
    if (spirv_code.empty()) return;

    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) return;

    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Scores (in/out)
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

    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    BufferDesc param_desc;
    param_desc.size = sizeof(AttentionSoftmaxParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    AttentionSoftmaxParams params;
    params.B = B;
    params.S = S;
    params.lds = lds;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, scores.buffer(), scores.offset(), scores.bytes());

    uint32_t workgroups[3] = {
        static_cast<uint32_t>((B * S + 255) / 256),
        1,
        1
    };

    backend->dispatch(pipeline, descriptor_set, workgroups);
    backend->wait_idle();

    backend->destroy_buffer(param_buffer);
    backend->destroy_descriptor_set(descriptor_set);
    backend->destroy_pipeline(pipeline);
    backend->destroy_shader_module(shader_module);
}

// ========== attention_output ==========

namespace {
struct AttentionOutputParams {
    int32_t B = 1;
    int32_t S = 0;
    int32_t H = 0;
    int32_t lda = 0;
    int32_t ldv = 0;
    int32_t ldo = 0;
    int32_t _pad = 0;
};
} // anonymous namespace

void attention_output(Tensor& out, const Tensor& attn, const Tensor& v) {
    Backend* backend = out.backend();
    if (!backend) return;

    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (!cpu_backend) return;

    VkDevice device = cpu_backend->device();
    if (device == VK_NULL_HANDLE) return;

    // attn: [B, S, S], v: [B, S, H], out: [B, S, H]
    Shape v_shape = v.shape();
    int B = v_shape.ndim == 3 ? v_shape[0] : 1;
    int S = v_shape.ndim == 3 ? v_shape[1] : v_shape[0];
    int H = v_shape[v_shape.ndim - 1];

    int lda = S;
    int ldv = H;
    int ldo = H;

    auto spirv_code = load_spirv_binary("attention_output");
    if (spirv_code.empty()) return;

    ShaderModuleDesc shader_desc;
    shader_desc.code = spirv_code.data();
    shader_desc.code_size = spirv_code.size() * sizeof(uint32_t);
    shader_desc.stage = ShaderStageFlags::COMPUTE;
    shader_desc.entry_point = "main";

    ShaderModule* shader_module = backend->create_shader_module(shader_desc);
    if (!shader_module) return;

    DescriptorSetLayoutDesc desc_set_layout;
    desc_set_layout.bindings = {
        {0, DescriptorType::UNIFORM_BUFFER, 1},   // params
        {1, DescriptorType::STORAGE_BUFFER, 1},   // Attention
        {2, DescriptorType::STORAGE_BUFFER, 1},   // V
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

    PipelineDesc pipeline_desc;
    pipeline_desc.shader = shader_module;
    pipeline_desc.layout = pipeline_layout;
    pipeline_desc.workgroup_size[0] = 16;
    pipeline_desc.workgroup_size[1] = 16;
    pipeline_desc.workgroup_size[2] = 1;

    Pipeline* pipeline = backend->create_pipeline(pipeline_desc);
    if (!pipeline) {
        backend->destroy_shader_module(shader_module);
        return;
    }

    DescriptorSet* descriptor_set = backend->create_descriptor_set(desc_set_layout);
    if (!descriptor_set) {
        backend->destroy_pipeline(pipeline);
        backend->destroy_shader_module(shader_module);
        return;
    }

    BufferDesc param_desc;
    param_desc.size = sizeof(AttentionOutputParams);
        param_desc.memory_type = MemoryType::HOST;
    Buffer* param_buffer = backend->create_buffer(param_desc);

    AttentionOutputParams params;
    params.B = B;
    params.S = S;
    params.H = H;
    params.lda = lda;
    params.ldv = ldv;
    params.ldo = ldo;

    param_buffer->copy_from_host(&params, 0, sizeof(params));

    descriptor_set->write_buffer(0, param_buffer, 0, sizeof(params));
    descriptor_set->write_buffer(1, attn.buffer(), attn.offset(), attn.bytes());
    descriptor_set->write_buffer(2, v.buffer(), v.offset(), v.bytes());
    descriptor_set->write_buffer(3, out.buffer(), out.offset(), out.bytes());

    uint32_t workgroups[3] = {
        static_cast<uint32_t>((H + 15) / 16),
        static_cast<uint32_t>((S + 15) / 16),
        static_cast<uint32_t>(B)
    };

    backend->dispatch(pipeline, descriptor_set, workgroups);
    backend->wait_idle();

    backend->destroy_buffer(param_buffer);
    backend->destroy_descriptor_set(descriptor_set);
    backend->destroy_pipeline(pipeline);
    backend->destroy_shader_module(shader_module);
}

} // namespace ops
} // namespace mtiny