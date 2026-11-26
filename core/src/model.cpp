#include "mtiny/model.h"
#include "mtiny/backend.h"
#include "mtiny/tensor.h"
#include <cstring>
#include <fstream>
#include <sstream>
#include <llama.h>
#include <gguf.h>

namespace mtiny {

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

    // Initialize llama.cpp backend
    llama_backend_init();

    // Model params
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;  // We manage GPU ourselves
    params.vocab_only = false;
    params.check_tensors = true;

    // Load model
    llama_model_ = llama_model_load_from_file(path.c_str(), params);
    if (!llama_model_) {
        return false;
    }

    // Create minimal context for tokenizer
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    ctx_params.n_batch = 512;
    ctx_params.embeddings = false;
    llama_ctx_ = llama_init_from_model(static_cast<llama_model*>(llama_model_), ctx_params);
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

    // Extract vocab
    vocab_.resize(config_.vocab_size);
    for (int i = 0; i < config_.vocab_size; ++i) {
        const char* piece = llama_vocab_get_text(static_cast<llama_vocab*>(llama_vocab_), i);
        if (piece) vocab_[i] = std::string(piece);
    }
    bos_token_ = llama_vocab_bos(static_cast<llama_vocab*>(llama_vocab_));
    eos_token_ = llama_vocab_eos(static_cast<llama_vocab*>(llama_vocab_));
    pad_token_ = llama_vocab_pad(static_cast<llama_vocab*>(llama_vocab_));

    // Extract weights
    extract_weights(backend);

    return true;
}

void Model::extract_weights(Backend* backend) {
    // Open GGUF file directly to iterate tensors
    struct gguf_init_params params = { false, nullptr };
    struct gguf_context* gguf_ctx = gguf_init_from_file(model_path_.c_str(), params);
    if (!gguf_ctx) {
        return;
    }

    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    weights_info_.reserve(n_tensors);
    layers_.resize(config_.n_layers);

    // Open file for reading tensor data
    FILE* file = fopen(model_path_.c_str(), "rb");
    if (!file) {
        gguf_free(gguf_ctx);
        return;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(gguf_ctx, i);
        if (!name) continue;

        // Get tensor info from GGUF
        const int64_t* ne = gguf_get_tensor_ne(gguf_ctx, i);
        enum ggml_type type = gguf_get_tensor_type(gguf_ctx, i);
        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, i);
        size_t tensor_size = gguf_get_tensor_size(gguf_ctx, i);

        WeightInfo info;
        info.name = name;
        info.shape = Shape(ne[0], ne[1], ne[2], ne[3]);
        info.dtype = static_cast<DataType>(type);
        info.is_quantized = ggml_is_quantized(type);
        weights_info_.push_back(info);

        // Read tensor data from file
        std::vector<uint8_t> tensor_data(tensor_size);
        fseek(file, tensor_offset, SEEK_SET);
        fread(tensor_data.data(), 1, tensor_size, file);

        // Create MTiny tensor
        Tensor t;
        if (backend) {
            t = backend->create_tensor(info.shape, info.dtype);
            t.copy_from_host(tensor_data.data(), tensor_size);
        } else {
            BufferDesc desc;
            desc.size = tensor_size;
            desc.memory_type = MemoryType::HOST;
            desc.mappable = true;
            desc.host_visible = true;
            Buffer* buf = backend ? backend->create_buffer(desc) : nullptr;
            t = Tensor::from_buffer(backend, buf, info.shape, info.dtype, 0);
            if (buf) buf->copy_from_host(tensor_data.data(), 0, tensor_size);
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
    for (const auto& t : owned_tensors_) {
        // Would need name stored in tensor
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
    if (!llama_vocab_) return {};

    std::string result;
    result.reserve(tokens.size() * 4);
    for (int token : tokens) {
        const char* piece = llama_vocab_get_text(static_cast<llama_vocab*>(llama_vocab_), token);
        if (piece) result.append(piece);
    }
    return result;
}

} // namespace mtiny