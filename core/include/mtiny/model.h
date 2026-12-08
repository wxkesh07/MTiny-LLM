#pragma once

#include "mtiny/types.h"
#include "mtiny/tensor.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace mtiny {

class Backend;

struct ModelConfig {
    enum Architecture : uint8_t {
        UNKNOWN = 0,
        LLAMA   = 1,
        MISTRAL = 2,
        GEMMA   = 3,
        QWEN    = 4,
        PHI     = 5,
        GPT2    = 6,
    } architecture = UNKNOWN;

    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;      // For GQA
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int max_seq_len = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    float rope_scaling = 1.0f;
    bool use_parallel_residual = false;
    bool use_qkv_bias = false;
    int num_experts = 0;     // For MoE
    int experts_per_token = 0;
};

struct WeightInfo {
    std::string name;
    Shape shape;
    DataType dtype;
    bool is_quantized = false;
};

class Model {
public:
    Model() = default;
    ~Model();

    // Load from GGUF file (uses llama.cpp internally)
    bool load_from_gguf(const std::string& path, Backend* backend = nullptr);

    // Load from MTiny format (pre-converted)
    bool load_from_mtiny(const std::string& path, Backend* backend);

    // Save to MTiny format (for faster loading)
    bool save_to_mtiny(const std::string& path) const;

    // Accessors
    const ModelConfig& config() const { return config_; }
    const std::vector<WeightInfo>& weights_info() const { return weights_info_; }
    const Tensor& get_weight(const std::string& name) const;
    Tensor& get_weight_mutable(const std::string& name);

    // Weight tensors (already on backend if loaded with backend)
    const Tensor& token_embd() const { return *token_embd_; }
    const Tensor& output_norm() const { return *output_norm_; }
    const Tensor& output() const { return *output_; }

    // Layer weights
    struct LayerWeights {
        Tensor* attn_norm = nullptr;
        Tensor* q_proj = nullptr;
        Tensor* k_proj = nullptr;
        Tensor* v_proj = nullptr;
        Tensor* o_proj = nullptr;
        Tensor* ffn_norm = nullptr;
        Tensor* gate_proj = nullptr;
        Tensor* up_proj = nullptr;
        Tensor* down_proj = nullptr;
        // MoE
        Tensor* gate = nullptr;
        Tensor* expert_gate_proj = nullptr;
        Tensor* expert_up_proj = nullptr;
        Tensor* expert_down_proj = nullptr;
    };
    const std::vector<LayerWeights>& layers() const { return layers_; }

    // Vocabulary
    const std::vector<std::string>& vocab() const { return vocab_; }
    int vocab_size() const { return config_.vocab_size; }
    int bos_token() const { return bos_token_; }
    int eos_token() const { return eos_token_; }
    int pad_token() const { return pad_token_; }

    // Tokenization (delegates to llama.cpp if available)
    std::vector<int> tokenize(const std::string& text, bool add_bos = true) const;
    std::string detokenize(const std::vector<int>& tokens) const;
    // Single-token piece, with the leading space that streaming needs.
    std::string token_to_piece(int token) const;

    // Chat template
    const std::string& chat_template() const { return chat_template_; }
    std::string apply_chat_template(const std::vector<std::pair<std::string, std::string>>& messages, bool add_assistant_prompt = true) const;

private:
    ModelConfig config_;
    std::vector<WeightInfo> weights_info_;
    std::vector<LayerWeights> layers_;
    std::vector<std::string> vocab_;
    int bos_token_ = -1;
    int eos_token_ = -1;
    int pad_token_ = -1;

    // Owned tensors
    std::vector<std::unique_ptr<Tensor>> owned_tensors_;
    Tensor* token_embd_ = nullptr;
    Tensor* output_norm_ = nullptr;
    Tensor* output_ = nullptr;

    // llama.cpp handles (if loaded via GGUF)
    void* llama_model_ = nullptr;
    void* llama_vocab_ = nullptr;
    void* llama_ctx_ = nullptr;
    std::string model_path_;  // Store path for tensor extraction
    std::string chat_template_;  // Jinja2 chat template from model metadata

    // Private helpers
    void extract_weights(Backend* backend);
    void assign_weight(const std::string& name, Tensor&& tensor);

    friend class Context;
};

} // namespace mtiny