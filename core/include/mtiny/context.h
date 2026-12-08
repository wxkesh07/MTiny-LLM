#pragma once

#include "mtiny/types.h"
#include "mtiny/tensor.h"
#include "mtiny/model.h"
#include <vector>
#include <functional>

namespace mtiny {

class Backend;
class Model;

struct GenerationConfig {
    float temperature = 1.0f;
    float top_p = 0.9f;
    int top_k = 40;
    float min_p = 0.0f;
    float repetition_penalty = 1.1f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int max_tokens = 512;
    int seed = -1;  // -1 = random
    bool ignore_eos = false;
    std::vector<int> stop_tokens;
    std::vector<int> logit_bias;  // vocab_size elements, 0 = no bias
};

struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    float prompt_time_ms = 0.0f;
    float generation_time_ms = 0.0f;
    float tokens_per_second = 0.0f;
};

using TokenCallback = std::function<bool(int token, const char* piece, void* user_data)>;
using ProgressCallback = std::function<void(int current, int total, void* user_data)>;

class KVCache {
public:
    KVCache() = default;
    ~KVCache();

    void init(Backend* backend, const ModelConfig& config, int max_batch = 1, int max_seq_len = 4096);
    void clear();
    void ensure_capacity(int seq_len);

    // Per-layer KV tensors
    struct LayerKV {
        Tensor k;  // [max_batch, max_seq_len, n_kv_heads, head_dim]
        Tensor v;  // [max_batch, max_seq_len, n_kv_heads, head_dim]
    };
    std::vector<LayerKV> layers;

    int max_seq_len = 0;
    int current_seq_len = 0;
    int max_batch = 1;
};

class Sampler {
public:
    Sampler(const GenerationConfig& config = {});
    ~Sampler();

    int sample(const float* logits, int vocab_size);
    void reset();

    void set_config(const GenerationConfig& config) { config_ = config; }
    const GenerationConfig& config() const { return config_; }

private:
    GenerationConfig config_;
    uint64_t rng_state_;
    std::vector<float> work_buffer_;
    std::vector<int> top_k_indices_;
};

class Context {
public:
    Context() = default;
    ~Context();

    // Initialize with model and backend
    bool init(Model* model, Backend* backend, int max_batch = 1, int max_seq_len = 4096);

    // Generation
    std::vector<int> generate(const std::vector<int>& prompt, const GenerationConfig& config = {},
                              TokenCallback callback = nullptr, void* user_data = nullptr);

    // Streaming generation (callback per token)
    bool generate_stream(const std::vector<int>& prompt, const GenerationConfig& config,
                         TokenCallback callback, void* user_data = nullptr);

    // Single forward pass (for custom loops)
    bool forward(const std::vector<int>& input_ids, int start_pos, float* logits_out);

    // KV cache management
    KVCache& kv_cache() { return kv_cache_; }
    const KVCache& kv_cache() const { return kv_cache_; }
    void clear_kv_cache();

    // State
    Model* model() const { return model_; }
    Backend* backend() const { return backend_; }
    int max_seq_len() const { return max_seq_len_; }
    int current_pos() const { return kv_cache_.current_seq_len; }

    // Stats
    GenerationStats last_stats() const { return last_stats_; }

private:
    Model* model_ = nullptr;
    Backend* backend_ = nullptr;
    KVCache kv_cache_;
    Sampler sampler_;
    GenerationConfig config_;
    GenerationStats last_stats_;

    int max_seq_len_ = 4096;
    int max_batch_ = 1;

    // Work tensors (pre-allocated)
    Tensor work_hidden_;      // [batch, seq, hidden]
    Tensor work_qkv_;         // [batch, seq, 3 * hidden]
    Tensor work_attn_out_;    // [batch, seq, hidden]
    Tensor work_ffn_;         // [batch, seq, intermediate]
    Tensor work_logits_;      // [batch, seq, vocab]

    // Layer forward
    bool layer_forward(int layer_idx, int start_pos, int seq_len);

    // Attention
    bool attention_forward(int layer_idx, int start_pos, int seq_len);

    // FFN
    bool ffn_forward(int layer_idx, int start_pos, int seq_len);

    // Sampling
    int sample_token(const float* logits);

    // Non-copyable
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
};

} // namespace mtiny