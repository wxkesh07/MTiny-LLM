#include "mtiny/model.h"
#include "mtiny/backend.h"
#include "mtiny/tensor.h"
#include <cstring>
#include <fstream>
#include <sstream>
#include <llama.h>
#include <gguf.h>
#include <ggml.h>
#include <vector>

namespace mtiny {

// Convert GGML type to MTiny DataType
static DataType ggml_type_to_mtiny(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:     return DataType::F32;
        case GGML_TYPE_F16:     return DataType::F16;
        case GGML_TYPE_BF16:    return DataType::BF16;
        case GGML_TYPE_Q4_0:    return DataType::Q4_0;
        case GGML_TYPE_Q4_1:    return DataType::Q4_1;
        case GGML_TYPE_Q5_0:    return DataType::Q5_0;
        case GGML_TYPE_Q5_1:    return DataType::Q5_1;
        case GGML_TYPE_Q8_0:    return DataType::Q8_0;
        case GGML_TYPE_Q8_1:    return DataType::Q8_1;
        case GGML_TYPE_Q2_K:    return DataType::Q2_K;
        case GGML_TYPE_Q3_K:    return DataType::Q3_K;
        case GGML_TYPE_Q4_K:    return DataType::Q4_K;
        case GGML_TYPE_Q5_K:    return DataType::Q5_K;
        case GGML_TYPE_Q6_K:    return DataType::Q6_K;
        case GGML_TYPE_I8:      return DataType::I8;
        case GGML_TYPE_I16:     return DataType::I16;
        case GGML_TYPE_I32:     return DataType::I32;
        case GGML_TYPE_I64:     return DataType::I64;
        case GGML_TYPE_F64:     return DataType::F64;
        default:
            return DataType::UNKNOWN;
    }
}

// Convert MTiny DataType to GGML type
static enum ggml_type mtiny_type_to_ggml(DataType type) {
    switch (type) {
        case DataType::F32:     return GGML_TYPE_F32;
        case DataType::F16:     return GGML_TYPE_F16;
        case DataType::BF16:    return GGML_TYPE_BF16;
        case DataType::Q4_0:    return GGML_TYPE_Q4_0;
        case DataType::Q4_1:    return GGML_TYPE_Q4_1;
        case DataType::Q5_0:    return GGML_TYPE_Q5_0;
        case DataType::Q5_1:    return GGML_TYPE_Q5_1;
        case DataType::Q8_0:    return GGML_TYPE_Q8_0;
        case DataType::Q8_1:    return GGML_TYPE_Q8_1;
        case DataType::Q2_K:    return GGML_TYPE_Q2_K;
        case DataType::Q3_K:    return GGML_TYPE_Q3_K;
        case DataType::Q4_K:    return GGML_TYPE_Q4_K;
        case DataType::Q5_K:    return GGML_TYPE_Q5_K;
        case DataType::Q6_K:    return GGML_TYPE_Q6_K;
        case DataType::I8:      return GGML_TYPE_I8;
        case DataType::I16:     return GGML_TYPE_I16;
        case DataType::I32:     return GGML_TYPE_I32;
        case DataType::I64:     return GGML_TYPE_I64;
        case DataType::F64:     return GGML_TYPE_F64;
        default:
            return GGML_TYPE_F32;  // Default fallback
    }
}

Model::~Model() {
    // Cleanup llama.cpp resources
    if (llama_ctx_) {
        llama_free(static_cast<llama_context*>(llama_ctx_));
    }
    if (llama_model_) {
        llama_model_free(static_cast<llama_model*>(llama_model_));
    }
    llama_backend_free();
}

bool Model::load_from_gguf(const std::string& path, Backend* backend) {
    // Store path for later tensor extraction
    model_path_ = path;

    // Disable Vulkan backend to avoid issues on Windows without lavapipe
    // Must be set before first llama_backend_init() call
    _putenv("GGML_DISABLE_VULKAN=1");

    // Initialize llama.cpp backend with only CPU
    llama_backend_init();

    // Model params
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;  // We manage GPU ourselves
    params.vocab_only = false;
    params.check_tensors = true;
    params.use_extra_bufts = false;

    // Load model
    printf("[MTiny] Model::load_from_gguf: calling llama_model_load_from_file\n");
    fflush(stdout);
    llama_model_ = llama_model_load_from_file(path.c_str(), params);
    printf("[MTiny] Model::load_from_gguf: llama_model_load_from_file returned\n");
    fflush(stdout);
    if (!llama_model_) {
        return false;
    }

    // Create minimal context for tokenizer
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    ctx_params.n_batch = 512;
    ctx_params.embeddings = false;
    printf("[MTiny] Model::load_from_gguf: calling llama_init_from_model\n");
    fflush(stdout);
    llama_ctx_ = llama_init_from_model(static_cast<llama_model*>(llama_model_), ctx_params);
    printf("[MTiny] Model::load_from_gguf: llama_init_from_model returned\n");
    fflush(stdout);
    if (!llama_ctx_) {
        llama_model_free(static_cast<llama_model*>(llama_model_));
        llama_model_ = nullptr;
        return false;
    }

    llama_vocab_ = const_cast<llama_vocab*>(llama_model_get_vocab(static_cast<llama_model*>(llama_model_)));

    // Extract config
    config_.architecture = static_cast<ModelConfig::Architecture>(llama_model_rope_type(static_cast<llama_model*>(llama_model_)));
    config_.n_layers = llama_model_n_layer(static_cast<llama_model*>(llama_model_));
    config_.n_heads = llama_model_n_head(static_cast<llama_model*>(llama_model_));
    config_.n_kv_heads = llama_model_n_head_kv(static_cast<llama_model*>(llama_model_));
    config_.hidden_size = llama_model_n_embd(static_cast<llama_model*>(llama_model_));
    config_.vocab_size = llama_vocab_n_tokens(static_cast<llama_vocab*>(llama_vocab_));
    config_.max_seq_len = llama_model_n_ctx_train(static_cast<llama_model*>(llama_model_));

    // llama.cpp has no public accessor for the FFN width, so read it from the
    // GGUF metadata. Without it every FFN matmul runs with K=N=0.
    {
        struct gguf_init_params gp = { false, nullptr };
        struct gguf_context* gc = gguf_init_from_file(model_path_.c_str(), gp);
        if (gc) {
            int idx = gguf_find_key(gc, "llama.feed_forward_length");
            if (idx >= 0) {
                enum gguf_type t = gguf_get_kv_type(gc, idx);
                if (t == GGUF_TYPE_UINT32) config_.intermediate_size = (int)gguf_get_val_u32(gc, idx);
                else if (t == GGUF_TYPE_INT32) config_.intermediate_size = gguf_get_val_i32(gc, idx);
                else if (t == GGUF_TYPE_UINT64) config_.intermediate_size = (int)gguf_get_val_u64(gc, idx);
            }
            int ei = gguf_find_key(gc, "llama.attention.layer_norm_rms_epsilon");
            if (ei >= 0 && gguf_get_kv_type(gc, ei) == GGUF_TYPE_FLOAT32) {
                config_.rms_norm_eps = gguf_get_val_f32(gc, ei);
            }
            int ri = gguf_find_key(gc, "llama.rope.freq_base");
            if (ri >= 0 && gguf_get_kv_type(gc, ri) == GGUF_TYPE_FLOAT32) {
                config_.rope_theta = gguf_get_val_f32(gc, ri);
            }
            gguf_free(gc);
        }
    }

    // Extract vocab
    vocab_.resize(config_.vocab_size);
    for (int i = 0; i < config_.vocab_size; ++i) {
        const char* piece = llama_vocab_get_text(static_cast<llama_vocab*>(llama_vocab_), i);
        if (piece) vocab_[i] = std::string(piece);
    }
    bos_token_ = llama_vocab_bos(static_cast<llama_vocab*>(llama_vocab_));
    eos_token_ = llama_vocab_eos(static_cast<llama_vocab*>(llama_vocab_));
    pad_token_ = llama_vocab_pad(static_cast<llama_vocab*>(llama_vocab_));

    // Extract chat template from model metadata
    struct gguf_init_params gguf_params = { false, nullptr };
    struct gguf_context* gguf_ctx_meta = gguf_init_from_file(model_path_.c_str(), gguf_params);
    if (gguf_ctx_meta) {
        int kv_idx = gguf_find_key(gguf_ctx_meta, "tokenizer.chat_template");
        if (kv_idx >= 0) {
            chat_template_ = gguf_get_val_str(gguf_ctx_meta, kv_idx);
            printf("[MTiny] Model::load_from_gguf: chat_template extracted (%zu chars)\n", chat_template_.size());
            fflush(stdout);
        }
        gguf_free(gguf_ctx_meta);
    }

    // Extract weights
    printf("[MTiny] Model::load_from_gguf: calling extract_weights\n");
    fflush(stdout);
    extract_weights(backend);
    printf("[MTiny] Model::load_from_gguf: extract_weights returned\n");
    fflush(stdout);

    return true;
}

void Model::extract_weights(Backend* backend) {
    printf("[MTiny] Model::extract_weights: start\n");
    fflush(stdout);

    // Open GGUF file directly to iterate tensors
    struct gguf_init_params params = { false, nullptr };
    struct gguf_context* gguf_ctx = gguf_init_from_file(model_path_.c_str(), params);
    if (!gguf_ctx) {
        printf("[MTiny] Model::extract_weights: gguf_init_from_file failed\n");
        fflush(stdout);
        return;
    }

    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    printf("[MTiny] Model::extract_weights: n_tensors = %lld\n", (long long)n_tensors);
    fflush(stdout);
    weights_info_.reserve(n_tensors);
    layers_.resize(config_.n_layers);

    // Open file for reading tensor data
    FILE* file = fopen(model_path_.c_str(), "rb");
    if (!file) {
        printf("[MTiny] Model::extract_weights: fopen failed\n");
        fflush(stdout);
        gguf_free(gguf_ctx);
        return;
    }

    // Get the tensor data section offset from the start of the file
    size_t data_offset = gguf_get_data_offset(gguf_ctx);
    printf("[MTiny] Model::extract_weights: data_offset = %zu\n", data_offset);
    fflush(stdout);

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(gguf_ctx, i);
        if (!name) continue;

        // Get tensor info from GGUF
        const int64_t* ne = gguf_get_tensor_ne(gguf_ctx, i);
        enum ggml_type type = gguf_get_tensor_type(gguf_ctx, i);
        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, i);
        size_t tensor_size = gguf_get_tensor_size(gguf_ctx, i);

        printf("[MTiny] Model::extract_weights: tensor %s: ne=[%lld, %lld, %lld, %lld], type=%d, size=%zu, offset=%zu\n",
               name, (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3], (int)type, tensor_size, tensor_offset);
        fflush(stdout);

        WeightInfo info;
        info.name = name;
        // Fix shape: if any dimension is 0, treat as 1 (for scalar tensors)
        int64_t dims[4] = {ne[0], ne[1], ne[2], ne[3]};
        for (int d = 0; d < 4; ++d) if (dims[d] == 0) dims[d] = 1;
        info.shape = Shape(dims[0], dims[1], dims[2], dims[3]);
        info.dtype = ggml_type_to_mtiny(type);
        info.is_quantized = ggml_is_quantized(type);
        weights_info_.push_back(info);

        // Read tensor data from file (tensor_offset is relative to data section)
        std::vector<uint8_t> tensor_data(tensor_size);
        fseek(file, data_offset + tensor_offset, SEEK_SET);
        fread(tensor_data.data(), 1, tensor_size, file);

        // Debug: print tensor info
        fprintf(stderr, "[MTiny] Model::extract_weights: tensor %s: ne=[%lld,%lld,%lld,%lld], type=%d, size=%zu\n",
                name, (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3], (int)type, tensor_size);

        if (!tensor_data.data()) {
            printf("[MTiny] Model::extract_weights: tensor %s has null data\n", name);
            fflush(stdout);
            continue;
        }

        // Debug: print tensor info
        fprintf(stderr, "[MTiny] Model::extract_weights: tensor %s: ne=[%lld,%lld,%lld,%lld], type=%d, size=%zu\n",
                name, (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3], (int)type, tensor_size);

        // Create MTiny tensor
        // Special handling: dequantize all quantized weight tensors (except norms which are F32)
        // Norm weights are typically F32 and don't need dequantization
        bool is_norm = (strstr(name, ".norm.weight") != nullptr);
        bool dequantize = info.is_quantized && !is_norm;
        DataType target_dtype = dequantize ? DataType::F16 : info.dtype;

        // GGUF ne[0]=inner_dim, ne[1]=outer_dim corresponds to row-major shape [outer_dim, inner_dim]
        // The data is already laid out correctly for this shape (ne[0] contiguous)
        Shape tensor_shape = info.shape;
        if (info.shape.ndim >= 2) {
            tensor_shape[0] = info.shape[1];
            tensor_shape[1] = info.shape[0];
        }

        Tensor t;
        {
            printf("[MTiny] Model::extract_weights: creating tensor %s (size=%zu, dtype=%d -> %d, is_quantized=%d, shape=[%lld,%lld])\n",
                   name, tensor_size, (int)info.dtype, (int)target_dtype, info.is_quantized,
                   (long long)tensor_shape[0], (long long)tensor_shape[1]);
            fflush(stdout);
            // Without a backend, allocate a host-owned tensor so the reference
            // path can still read weights. The storage is (re)filled below.
            if (backend) {
                t = backend->create_tensor(tensor_shape, target_dtype);
            } else {
                size_t host_bytes = dequantize ? (size_t)tensor_shape.numel() * sizeof(uint16_t)
                                               : tensor_size;
                t = Tensor::from_host_owned(nullptr, host_bytes, tensor_shape, target_dtype);
            }
            printf("[MTiny] Model::extract_weights: tensor created\n");
            fflush(stdout);

            if (dequantize && info.is_quantized) {
                // Dequantize using ggml
                printf("[MTiny] Model::extract_weights: dequantizing %s from type %d to F16\n", name, (int)info.dtype);
                fflush(stdout);

                // Convert mtiny DataType to ggml_type
                ggml_type ggml_src_type = mtiny_type_to_ggml(info.dtype);

                size_t num_elements = info.shape[0] * info.shape[1];

                // Allocate F32 buffer for dequantization
                std::vector<float> f32_data(num_elements);

                // Debug tensor flag
                bool is_debug_tensor = (strcmp(name, "token_embd.weight") == 0 || strcmp(name, "output.weight") == 0 || strcmp(name, "blk.0.ffn_gate.weight") == 0);

                // Manual dequantization with plane-major to row-major conversion
                int64_t inner_dim = info.shape[0];  // ne[0] - elements per row
                int64_t outer_dim = info.shape[1];  // ne[1] - number of rows
                int64_t blck_size = 256;  // QK_K = 256 for all K-quants

                fprintf(stderr, "[MTiny] Model::extract_weights: manual dequantizing %s (rows=%lld, row_len=%lld, blck_size=%lld, ggml_type=%d)\n",
                        name, (long long)outer_dim, (long long)inner_dim, (long long)blck_size, (int)ggml_src_type);

                int64_t blocks_per_row = (inner_dim + blck_size - 1) / blck_size;
                size_t row_size_bytes = ggml_row_size(ggml_src_type, inner_dim);
                size_t block_size_bytes = row_size_bytes / blocks_per_row;
                size_t plane_size_bytes = outer_dim * block_size_bytes;

                fprintf(stderr, "[MTiny] Model::extract_weights: blocks_per_row=%lld, block_size=%zu, plane_size=%zu, row_size=%zu\n",
                        (long long)blocks_per_row, block_size_bytes, plane_size_bytes, row_size_bytes);

                // Debug: print first few bytes of quantized data
                if (is_debug_tensor) {
                    fprintf(stderr, "[MTiny] Model::extract_weights: %s quantized data first 32 bytes: ", name);
                    for (int i = 0; i < 32; ++i) {
                        fprintf(stderr, "%02x ", ((uint8_t*)tensor_data.data())[i]);
                    }
                    fprintf(stderr, "\n");
                }

                // For K-quants with multiple blocks per row, use column-major blocks layout (per GGUF spec)
                // This matches the GGUF specification: "blocks are stored in the same order as the original tensor data"
                // For column-major tensors, this means column 0 all blocks, column 1 all blocks, etc.
                // In our code, "row" = column index (outer_dim), so this is row-major blocks in our view.
                bool use_plane_major = false;  // Disabled: use column-major blocks for all tensors
                if (use_plane_major) {
                    fprintf(stderr, "[MTiny] Model::extract_weights: using PLANE-MAJOR layout for K-quants (gathering blocks per row)\n");

                    std::vector<uint8_t> row_quant_data(row_size_bytes);

                    for (int64_t row = 0; row < outer_dim; ++row) {
                        for (int64_t b = 0; b < blocks_per_row; ++b) {
                            const uint8_t* block_ptr = (const uint8_t*)tensor_data.data() + b * plane_size_bytes + row * block_size_bytes;
                            uint8_t* row_block_dst = row_quant_data.data() + b * block_size_bytes;
                            memcpy(row_block_dst, block_ptr, block_size_bytes);

                            if (is_debug_tensor && row < 3 && b == 0) {
                                fprintf(stderr, "[MTiny] Model::extract_weights: %s row %lld block %lld quantized data first 32 bytes: ", name, (long long)row, (long long)b);
                                for (int i = 0; i < 32; ++i) {
                                    fprintf(stderr, "%02x ", block_ptr[i]);
                                }
                                fprintf(stderr, "\n");
                            }
                        }

                        float* row_dst = f32_data.data() + row * inner_dim;
                        {
                            const ggml_type_traits* qtype = ggml_get_type_traits(ggml_src_type);
                            if (qtype && qtype->to_float) {
                                qtype->to_float(row_quant_data.data(), row_dst, inner_dim);
                            } else {
                                fprintf(stderr, "[MTiny] Model::extract_weights: WARNING - no dequantize function for type %d\n", (int)ggml_src_type);
                            }
                        }

                        if (is_debug_tensor && row < 3) {
                            fprintf(stderr, "[MTiny] Model::extract_weights: %s row %lld dequantized F32 sample (first 10): ", name, (long long)row);
                            for (int i = 0; i < 10; ++i) {
                                fprintf(stderr, "%.4f ", row_dst[i]);
                            }
                            fprintf(stderr, "\n");
                        }
                    }
                } else {
                    fprintf(stderr, "[MTiny] Model::extract_weights: using ROW-MAJOR layout\n");
                    const uint8_t* quant_ptr = (const uint8_t*)tensor_data.data();
                    for (int64_t row = 0; row < outer_dim; ++row) {
                        if (is_debug_tensor && row < 3) {
                            fprintf(stderr, "[MTiny] Model::extract_weights: %s row %lld quantized data first 32 bytes: ", name, (long long)row);
                            for (int i = 0; i < 32; ++i) {
                                fprintf(stderr, "%02x ", quant_ptr[i]);
                            }
                            fprintf(stderr, "\n");
                        }

                        float* row_dst = f32_data.data() + row * inner_dim;
                        {
                            const ggml_type_traits* qtype = ggml_get_type_traits(ggml_src_type);
                            if (qtype && qtype->to_float) {
                                qtype->to_float(quant_ptr, row_dst, inner_dim);
                            } else {
                                fprintf(stderr, "[MTiny] Model::extract_weights: WARNING - no dequantize function for type %d\n", (int)ggml_src_type);
                            }
                        }

                        quant_ptr += row_size_bytes;

                        if (is_debug_tensor && row < 3) {
                            fprintf(stderr, "[MTiny] Model::extract_weights: %s row %lld dequantized F32 sample (first 10): ", name, (long long)row);
                            for (int i = 0; i < 10; ++i) {
                                fprintf(stderr, "%.4f ", row_dst[i]);
                            }
                            fprintf(stderr, "\n");
                        }
                    }
                }

                if (is_debug_tensor) {
                    fprintf(stderr, "[MTiny] Model::extract_weights: %s dequantized F32 sample (first 10): ", name);
                    for (int i = 0; i < 10; ++i) {
                        fprintf(stderr, "%.4f ", f32_data[i]);
                    }
                    fprintf(stderr, "\n");
                    fprintf(stderr, "[MTiny] Model::extract_weights: %s dequantized F32 token 1 (idx 2048..2057): ", name);
                    for (int i = 0; i < 10; ++i) {
                        fprintf(stderr, "%.4f ", f32_data[2048 + i]);
                    }
                    fprintf(stderr, "\n");
                    fprintf(stderr, "[MTiny] Model::extract_weights: %s dequantized F32 token 2 (idx 4096..4105): ", name);
                    for (int i = 0; i < 10; ++i) {
                        fprintf(stderr, "%.4f ", f32_data[4096 + i]);
                    }
                    fprintf(stderr, "\n");
                }

                // Convert F32 to F16
                    std::vector<ggml_fp16_t> f16_data(num_elements);
                    for (size_t i = 0; i < num_elements; ++i) {
                        f16_data[i] = ggml_fp32_to_fp16(f32_data[i]);
                    }

                    if (is_debug_tensor) {
                        fprintf(stderr, "[MTiny] Model::extract_weights: %s dequantized F16 sample: ", name);
                        for (int i = 0; i < 10; ++i) {
                            fprintf(stderr, "%.4f ", ggml_fp16_to_fp32(f16_data[i]));
                        }
                        fprintf(stderr, "\n");
                    }

                    t.copy_from_host(f16_data.data(), num_elements * sizeof(ggml_fp16_t));

                    fprintf(stderr, "[MTiny] Model::extract_weights: dequantize done\n");
            } else {
                t.copy_from_host(tensor_data.data(), tensor_size);
            }
            printf("[MTiny] Model::extract_weights: copy done\n");
            fflush(stdout);
        }

        // Assign to layer structure
        assign_weight(name, std::move(t));
    }

    fclose(file);
    gguf_free(gguf_ctx);
}

void Model::assign_weight(const std::string& name, Tensor&& tensor) {
    // Store in owned_tensors_ to manage lifetime
    owned_tensors_.push_back(std::make_unique<Tensor>(std::move(tensor)));
    Tensor* t = owned_tensors_.back().get();

    // Map to layer structure based on name patterns
    // token_embd.weight
    // output_norm.weight
    // output.weight
    // blk.{i}.attn_norm.weight
    // blk.{i}.attn_q.weight / attn_k.weight / attn_v.weight / attn_output.weight
    // blk.{i}.ffn_norm.weight
    // blk.{i}.ffn_gate.weight / ffn_up.weight / ffn_down.weight

    if (name == "token_embd.weight") {
        token_embd_ = t;
    } else if (name == "output_norm.weight") {
        output_norm_ = t;
    } else if (name == "output.weight") {
        output_ = t;
    } else if (name.rfind("blk.", 0) == 0) {
        // Parse layer index
        size_t dot1 = name.find('.', 4);
        if (dot1 != std::string::npos) {
            int layer = std::stoi(name.substr(4, dot1 - 4));
            if (layer >= 0 && layer < config_.n_layers) {
                std::string suffix = name.substr(dot1 + 1);
                LayerWeights& lw = layers_[layer];

                if (suffix == "attn_norm.weight") lw.attn_norm = t;
                else if (suffix == "attn_q.weight") lw.q_proj = t;
                else if (suffix == "attn_k.weight") lw.k_proj = t;
                else if (suffix == "attn_v.weight") lw.v_proj = t;
                else if (suffix == "attn_output.weight") lw.o_proj = t;
                else if (suffix == "ffn_norm.weight") lw.ffn_norm = t;
                else if (suffix == "ffn_gate.weight") lw.gate_proj = t;
                else if (suffix == "ffn_up.weight") lw.up_proj = t;
                else if (suffix == "ffn_down.weight") lw.down_proj = t;
                else if (suffix == "gate.weight") lw.gate = t;
                else if (suffix == "ffn_gate_exps.weight") lw.expert_gate_proj = t;
                else if (suffix == "ffn_up_exps.weight") lw.expert_up_proj = t;
                else if (suffix == "ffn_down_exps.weight") lw.expert_down_proj = t;
            }
        }
    }
}

const Tensor& Model::get_weight(const std::string& name) const {
    // Map name to the correct tensor pointer
    if (name == "token_embd.weight") {
        return *token_embd_;
    } else if (name == "output_norm.weight") {
        return *output_norm_;
    } else if (name == "output.weight") {
        return *output_;
    } else if (name.rfind("blk.", 0) == 0) {
        size_t dot1 = name.find('.', 4);
        if (dot1 != std::string::npos) {
            int layer = std::stoi(name.substr(4, dot1 - 4));
            if (layer >= 0 && layer < config_.n_layers) {
                std::string suffix = name.substr(dot1 + 1);
                const LayerWeights& lw = layers_[layer];
                if (suffix == "attn_norm.weight") return *lw.attn_norm;
                else if (suffix == "attn_q.weight") return *lw.q_proj;
                else if (suffix == "attn_k.weight") return *lw.k_proj;
                else if (suffix == "attn_v.weight") return *lw.v_proj;
                else if (suffix == "attn_output.weight") return *lw.o_proj;
                else if (suffix == "ffn_norm.weight") return *lw.ffn_norm;
                else if (suffix == "ffn_gate.weight") return *lw.gate_proj;
                else if (suffix == "ffn_up.weight") return *lw.up_proj;
                else if (suffix == "ffn_down.weight") return *lw.down_proj;
                else if (suffix == "gate.weight") return *lw.gate;
                else if (suffix == "ffn_gate_exps.weight") return *lw.expert_gate_proj;
                else if (suffix == "ffn_up_exps.weight") return *lw.expert_up_proj;
                else if (suffix == "ffn_down_exps.weight") return *lw.expert_down_proj;
            }
        }
    }
    static Tensor empty;
    return empty;
}

Tensor& Model::get_weight_mutable(const std::string& name) {
    return const_cast<Tensor&>(get_weight(name));
}

bool Model::load_from_mtiny(const std::string& path, Backend* backend) {
    // TODO: Implement MTiny format loading
    return false;
}

bool Model::save_to_mtiny(const std::string& path) const {
    // TODO: Implement MTiny format saving
    return false;
}

std::vector<int> Model::tokenize(const std::string& text, bool add_bos) const {
    if (!llama_vocab_) return {};

    std::vector<llama_token> tokens(text.size() + 2);
    int n = llama_tokenize(static_cast<llama_vocab*>(llama_vocab_), text.c_str(), text.size(),
                           tokens.data(), tokens.size(), add_bos, true);
    if (n < 0) return {};

    tokens.resize(n);
    return std::vector<int>(tokens.begin(), tokens.end());
}

std::string Model::detokenize(const std::vector<int>& tokens) const {
    if (!llama_vocab_ || tokens.empty()) return {};

    std::vector<llama_token> llama_tokens(tokens.begin(), tokens.end());
    std::string result;
    result.resize(std::max<size_t>(result.capacity(), tokens.size() * 4));

    int32_t n_chars = llama_detokenize(
        static_cast<llama_vocab*>(llama_vocab_),
        llama_tokens.data(),
        static_cast<int32_t>(llama_tokens.size()),
        &result[0],
        static_cast<int32_t>(result.size()),
        true,  // remove_special
        false  // unparse_special
    );

    if (n_chars < 0) {
        result.resize(-n_chars);
        n_chars = llama_detokenize(
            static_cast<llama_vocab*>(llama_vocab_),
            llama_tokens.data(),
            static_cast<int32_t>(llama_tokens.size()),
            &result[0],
            static_cast<int32_t>(result.size()),
            true,  // remove_special
            false  // unparse_special
        );
    }

    result.resize(n_chars);
    return result;
}

std::string Model::token_to_piece(int token) const {
    if (!llama_vocab_) return {};
    char buf[256];
    int n = llama_token_to_piece(static_cast<llama_vocab*>(llama_vocab_), token,
                                 buf, sizeof(buf), 0, false);
    if (n < 0) {
        std::string big((size_t)(-n), '\0');
        n = llama_token_to_piece(static_cast<llama_vocab*>(llama_vocab_), token,
                                 big.data(), (int32_t)big.size(), 0, false);
        if (n < 0) return {};
        big.resize((size_t)n);
        return big;
    }
    return std::string(buf, (size_t)n);
}

std::string Model::apply_chat_template(const std::vector<std::pair<std::string, std::string>>& messages, bool add_assistant_prompt) const {
    if (chat_template_.empty() || !llama_vocab_) {
        return "";
    }

    // Convert to llama_chat_message format
    std::vector<llama_chat_message> llama_messages;
    llama_messages.reserve(messages.size());
    for (const auto& msg : messages) {
        llama_chat_message lm;
        lm.role = msg.first.c_str();
        lm.content = msg.second.c_str();
        llama_messages.push_back(lm);
    }

    // Allocate buffer (2x total message length as recommended)
    size_t total_len = 0;
    for (const auto& msg : messages) {
        total_len += msg.first.size() + msg.second.size();
    }
    size_t buf_size = total_len * 2 + 1024;
    std::string buffer;
    buffer.resize(buf_size);

    int32_t n_chars = llama_chat_apply_template(
        chat_template_.c_str(),
        llama_messages.data(),
        static_cast<int32_t>(llama_messages.size()),
        add_assistant_prompt,
        &buffer[0],
        static_cast<int32_t>(buffer.size())
    );

    if (n_chars < 0) {
        buffer.resize(-n_chars);
        n_chars = llama_chat_apply_template(
            chat_template_.c_str(),
            llama_messages.data(),
            static_cast<int32_t>(llama_messages.size()),
            add_assistant_prompt,
            &buffer[0],
            static_cast<int32_t>(buffer.size())
        );
    }

    if (n_chars > 0) {
        buffer.resize(n_chars);
        return buffer;
    }
    return "";
}

} // namespace mtiny