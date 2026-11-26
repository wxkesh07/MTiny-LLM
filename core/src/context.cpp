#include "mtiny/context.h"
#include "mtiny/model.h"
#include "mtiny/backend.h"
#include "mtiny/tensor.h"
#include <chrono>
#include <random>
#include <algorithm>
#include <cstdint>
#include <llama.h>

namespace mtiny {

KVCache::~KVCache() {
    // Tensors cleaned up via RAII
}

void KVCache::init(Backend* backend, const ModelConfig& config, int max_batch, int max_seq_len) {
    this->max_seq_len = max_seq_len;
    this->max_batch = max_batch;
    this->current_seq_len = 0;

    int head_dim = config.hidden_size / config.n_heads;
    int kv_heads = config.n_kv_heads ? config.n_kv_heads : config.n_heads;

    Shape kv_shape = {max_batch, max_seq_len, kv_heads, head_dim};

    layers.resize(config.n_layers);
    for (int i = 0; i < config.n_layers; ++i) {
        layers[i].k = backend->create_tensor(kv_shape, DataType::F16);
        layers[i].v = backend->create_tensor(kv_shape, DataType::F16);
    }
}

void KVCache::clear() {
    current_seq_len = 0;
}

void KVCache::ensure_capacity(int seq_len) {
    if (seq_len <= max_seq_len) return;
    // Would need to reallocate - for now just assert
}

Sampler::Sampler(const GenerationConfig& config) : config_(config) {
    std::random_device rd;
    rng_state_ = rd();
    work_buffer_.resize(32768);
    top_k_indices_.resize(32768);
}

Sampler::~Sampler() = default;

void Sampler::reset() {
    std::random_device rd;
    rng_state_ = rd();
}

int Sampler::sample(const float* logits, int vocab_size) {
    // Copy logits to work buffer
    std::copy(logits, logits + vocab_size, work_buffer_.data());
    float* probs = work_buffer_.data();

    // Temperature
    if (config_.temperature > 0.0f && config_.temperature != 1.0f) {
        for (int i = 0; i < vocab_size; ++i) {
            probs[i] /= config_.temperature;
        }
    }

    // Repetition penalty (would need token history)

    // Softmax
    float max_logit = probs[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (probs[i] > max_logit) max_logit = probs[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
        probs[i] = expf(probs[i] - max_logit);
        sum += probs[i];
    }
    for (int i = 0; i < vocab_size; ++i) {
        probs[i] /= sum;
    }

    // Top-k
    int k = std::min(config_.top_k, vocab_size);
    if (k > 0 && k < vocab_size) {
        // Partial sort for top-k
        for (int i = 0; i < vocab_size; ++i) top_k_indices_[i] = i;
        std::partial_sort(top_k_indices_.data(), top_k_indices_.data() + k, top_k_indices_.data() + vocab_size,
            [probs](int a, int b) { return probs[a] > probs[b]; });

        // Zero out non-top-k
        for (int i = k; i < vocab_size; ++i) {
            probs[top_k_indices_[i]] = 0.0f;
        }

        // Renormalize
        sum = 0.0f;
        for (int i = 0; i < k; ++i) sum += probs[top_k_indices_[i]];
        for (int i = 0; i < k; ++i) probs[top_k_indices_[i]] /= sum;
    }

    // Top-p (nucleus)
    if (config_.top_p > 0.0f && config_.top_p < 1.0f) {
        std::vector<std::pair<float, int>> sorted;
        sorted.reserve(vocab_size);
        for (int i = 0; i < vocab_size; ++i) {
            if (probs[i] > 0) sorted.emplace_back(probs[i], i);
        }
        std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

        float cumsum = 0.0f;
        int cutoff = sorted.size();
        for (int i = 0; i < (int)sorted.size(); ++i) {
            cumsum += sorted[i].first;
            if (cumsum >= config_.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        for (int i = cutoff; i < (int)sorted.size(); ++i) {
            probs[sorted[i].second] = 0.0f;
        }

        // Renormalize
        sum = 0.0f;
        for (int i = 0; i < vocab_size; ++i) sum += probs[i];
        if (sum > 0) {
            for (int i = 0; i < vocab_size; ++i) probs[i] /= sum;
        }
    }

    // Sample
    std::mt19937 rng(rng_state_);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    rng_state_ = rng();

    float cumsum = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
        cumsum += probs[i];
        if (r <= cumsum) return i;
    }
    return vocab_size - 1;
}

Context::~Context() = default;

bool Context::init(Model* model, Backend* backend, int max_batch, int max_seq_len) {
    model_ = model;
    backend_ = backend;
    max_seq_len_ = max_seq_len;
    max_batch_ = max_batch;

    kv_cache_.init(backend, model->config(), max_batch, max_seq_len);

    // Pre-allocate work tensors
    const auto& config = model->config();
    Shape hidden_shape = {max_batch, max_seq_len, config.hidden_size};
    Shape qkv_shape = {max_batch, max_seq_len, config.hidden_size * 3};
    Shape logits_shape = {max_batch, max_seq_len, config.vocab_size};

    work_hidden_ = backend->create_tensor(hidden_shape, DataType::F16);
    work_qkv_ = backend->create_tensor(qkv_shape, DataType::F16);
    work_attn_out_ = backend->create_tensor(hidden_shape, DataType::F16);
    work_ffn_ = backend->create_tensor({max_batch, max_seq_len, config.intermediate_size}, DataType::F16);
    work_logits_ = backend->create_tensor(logits_shape, DataType::F32);

    return true;
}

std::vector<int> Context::generate(const std::vector<int>& prompt, const GenerationConfig& config,
                                   TokenCallback callback, void* user_data) {
    config_ = config;
    sampler_.set_config(config);
    sampler_.reset();

    last_stats_ = {};
    auto start_time = std::chrono::high_resolution_clock::now();

    std::vector<int> all_tokens = prompt;
    std::vector<int> generated;
    generated.reserve(config.max_tokens);

    // Process prompt
    int prompt_len = prompt.size();
    last_stats_.prompt_tokens = prompt_len;

    if (!forward(prompt, 0, nullptr)) return {};

    auto prompt_end = std::chrono::high_resolution_clock::now();
    last_stats_.prompt_time_ms = std::chrono::duration<float, std::milli>(prompt_end - start_time).count();

    // Generate tokens
    int start_pos = prompt_len;
    for (int i = 0; i < config.max_tokens; ++i) {
        // Get logits for last position
        float* logits = static_cast<float*>(work_logits_.map());
        int vocab_size = model_->vocab_size();

        int token = sampler_.sample(logits + (start_pos - 1) * vocab_size, vocab_size);
        work_logits_.unmap();

        // Check stop conditions
        if (token == model_->eos_token() && !config.ignore_eos) break;
        if (std::find(config.stop_tokens.begin(), config.stop_tokens.end(), token) != config.stop_tokens.end()) break;

        generated.push_back(token);
        all_tokens.push_back(token);

        // Callback
        if (callback) {
            const char* piece = "";
            // Would need detokenize
            if (!callback(token, piece, user_data)) break;
        }

        // Forward with new token
        std::vector<int> next_token = {token};
        if (!forward(next_token, start_pos, nullptr)) break;
        start_pos++;
    }

    auto gen_end = std::chrono::high_resolution_clock::now();
    last_stats_.generated_tokens = generated.size();
    last_stats_.generation_time_ms = std::chrono::duration<float, std::milli>(gen_end - prompt_end).count();
    if (last_stats_.generation_time_ms > 0) {
        last_stats_.tokens_per_second = generated.size() / (last_stats_.generation_time_ms / 1000.0f);
    }

    return generated;
}

bool Context::generate_stream(const std::vector<int>& prompt, const GenerationConfig& config,
                              TokenCallback callback, void* user_data) {
    return !generate(prompt, config, callback, user_data).empty();
}

bool Context::forward(const std::vector<int>& input_ids, int start_pos, float* logits_out) {
    int seq_len = input_ids.size();
    if (start_pos + seq_len > max_seq_len_) return false;

    const auto& config = model_->config();
    int hidden_size = config.hidden_size;

    // ========== Embedding Lookup ==========
    // work_hidden_[start_pos:start_pos+seq_len] = token_embd[input_ids]
    // For now, use a simple CPU fallback
    {
        // Map the embedding table and work_hidden (both F16, stored as uint16_t)
        uint16_t* token_embd = static_cast<uint16_t*>(model_->token_embd().map());
        uint16_t* work_hidden = static_cast<uint16_t*>(work_hidden_.map());

        if (token_embd && work_hidden) {
            for (int i = 0; i < seq_len; ++i) {
                int token_id = input_ids[i];
                if (token_id >= 0 && token_id < config.vocab_size) {
                    const uint16_t* src = token_embd + token_id * hidden_size;
                    uint16_t* dst = work_hidden + (start_pos + i) * hidden_size;
                    std::memcpy(dst, src, hidden_size * sizeof(uint16_t));
                }
            }
        }
        model_->token_embd().unmap();
        work_hidden_.unmap();
    }

    // ========== Layer Forward ==========
    for (int layer_idx = 0; layer_idx < config.n_layers; ++layer_idx) {
        if (!layer_forward(layer_idx, start_pos, seq_len)) return false;
    }

    // Update KV cache length
    kv_cache_.current_seq_len = start_pos + seq_len;

    // ========== Output Norm ==========
    // rms_norm(work_hidden_, output_norm) - only last position for generation
    {
        // Create a view of the last position
        Shape last_pos_shape = {1, hidden_size};
        Tensor last_hidden = work_hidden_.view(last_pos_shape);
        last_hidden = last_hidden.slice(0, start_pos + seq_len - 1, start_pos + seq_len);

        Tensor last_out = work_hidden_.view(last_pos_shape);
        last_out = last_out.slice(0, start_pos + seq_len - 1, start_pos + seq_len);

        ops::rms_norm(last_out, last_hidden, model_->output_norm(), 1e-6f);
    }

    // ========== Output Projection ==========
    // matmul(work_logits_, work_hidden_, output_weight) - only last position
    {
        Shape last_pos_shape = {1, hidden_size};
        Tensor last_hidden = work_hidden_.view(last_pos_shape);
        last_hidden = last_hidden.slice(0, start_pos + seq_len - 1, start_pos + seq_len);

        Shape logits_shape = {1, config.vocab_size};
        Tensor last_logits = work_logits_.view(logits_shape);
        last_logits = last_logits.slice(0, start_pos + seq_len - 1, start_pos + seq_len);

        ops::matmul(last_logits, last_hidden, model_->output(), false, false);
    }

    if (logits_out) {
        work_logits_.copy_to_host(logits_out, work_logits_.bytes());
    }

    return true;
}

bool Context::layer_forward(int layer_idx, int start_pos, int seq_len) {
    const auto& layer = model_->layers()[layer_idx];
    const auto& config = model_->config();
    int hidden_size = config.hidden_size;
    int n_heads = config.n_heads;
    int n_kv_heads = config.n_kv_heads ? config.n_kv_heads : n_heads;
    int head_dim = hidden_size / n_heads;

    // Create views for the current sequence positions
    Shape seq_shape = {1, seq_len, hidden_size};
    Tensor seq_hidden = work_hidden_.view(seq_shape);
    seq_hidden = seq_hidden.slice(0, start_pos, start_pos + seq_len);

    // Save attention residual (input to attention block)
    Tensor attn_residual = work_qkv_.view(seq_shape);
    attn_residual = attn_residual.slice(0, start_pos, start_pos + seq_len);
    ops::copy(attn_residual, seq_hidden);

    // ========== Attention Block ==========
    // 1. Pre-norm: rms_norm(work_hidden_, attn_norm)
    Tensor normed = work_ffn_.view(seq_shape);  // Reuse work_ffn_ as temporary
    normed = normed.slice(0, start_pos, start_pos + seq_len);
    ops::rms_norm(normed, seq_hidden, layer.attn_norm, 1e-6f);

    // 2. QKV projection
    Shape qkv_shape = {1, seq_len, hidden_size * 3};
    Tensor qkv = work_qkv_.view(qkv_shape);
    qkv = qkv.slice(0, start_pos, start_pos + seq_len);

    // Q projection: [1, seq_len, hidden_size] = [1, seq_len, hidden] x [hidden, hidden]
    Tensor q_view = qkv.view({1, seq_len, hidden_size});
    q_view = q_view.slice(1, 0, hidden_size);
    ops::matmul(q_view, normed, layer.q_proj, false, false);

    // K projection: [1, seq_len, hidden_size] = [1, seq_len, hidden] x [hidden, hidden]
    // But K cache has shape [1, max_seq_len, n_kv_heads, head_dim]
    Tensor k_view = qkv.view({1, seq_len, hidden_size});
    k_view = k_view.slice(1, hidden_size, 2 * hidden_size);
    ops::matmul(k_view, normed, layer.k_proj, false, false);

    // V projection
    Tensor v_view = qkv.view({1, seq_len, hidden_size});
    v_view = v_view.slice(1, 2 * hidden_size, 3 * hidden_size);
    ops::matmul(v_view, normed, layer.v_proj, false, false);

    // 3. Apply RoPE to Q and K
    float rope_theta = config.rope_theta;
    ops::rope(q_view, q_view, start_pos, hidden_size, rope_theta);
    ops::rope(k_view, k_view, start_pos, hidden_size, rope_theta);

    // 4. Update KV Cache
    // Get KV cache for this layer
    auto& layer_kv = kv_cache_.layers[layer_idx];

    // Copy current K/V to cache at position start_pos
    for (int s = 0; s < seq_len; ++s) {
        int cache_pos = start_pos + s;
        if (cache_pos >= kv_cache_.max_seq_len) break;

        // Copy K: k_view[:, s, :] -> layer_kv.k[:, cache_pos, :, :]
        Tensor k_src = k_view.view({1, seq_len, n_kv_heads, head_dim});
        k_src = k_src.slice(1, s, s + 1);
        Tensor k_dst = layer_kv.k.view({1, kv_cache_.max_seq_len, n_kv_heads, head_dim});
        k_dst = k_dst.slice(1, cache_pos, cache_pos + 1);
        ops::copy(k_dst, k_src);

        // Copy V: v_view[:, s, :] -> layer_kv.v[:, cache_pos, :, :]
        Tensor v_src = v_view.view({1, seq_len, n_kv_heads, head_dim});
        v_src = v_src.slice(1, s, s + 1);
        Tensor v_dst = layer_kv.v.view({1, kv_cache_.max_seq_len, n_kv_heads, head_dim});
        v_dst = v_dst.slice(1, cache_pos, cache_pos + 1);
        ops::copy(v_dst, v_src);
    }

    // 5. Attention scores with full KV cache
    int kv_seq_len = start_pos + seq_len;
    Shape scores_shape = {1, seq_len, kv_seq_len};
    Tensor scores = work_attn_out_.view(scores_shape);
    scores = scores.slice(0, start_pos, start_pos + seq_len);

    // Get full K from cache
    Tensor k_cache = layer_kv.k.view({1, kv_cache_.max_seq_len, n_kv_heads, head_dim});
    k_cache = k_cache.slice(1, 0, kv_seq_len);

    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ops::attention_scores(scores, q_view, k_cache, scale);

    // 6. Softmax
    ops::attention_softmax(scores, scores, nullptr);

    // 7. Attention output with full V cache
    Tensor v_cache = layer_kv.v.view({1, kv_cache_.max_seq_len, n_kv_heads, head_dim});
    v_cache = v_cache.slice(1, 0, kv_seq_len);

    // Output goes to seq_hidden
    ops::attention_output(seq_hidden, scores, v_cache);

    // 8. Output projection: matmul(work_hidden_, work_hidden_, o_proj)
    ops::matmul(seq_hidden, seq_hidden, layer.o_proj, false, false);

    // 9. Attention residual add: seq_hidden = seq_hidden + attn_residual
    ops::add(seq_hidden, seq_hidden, attn_residual);

    // ========== FFN Block ==========
    if (!ffn_forward(layer_idx, start_pos, seq_len)) return false;

    return true;
}

bool Context::attention_forward(int layer_idx, int start_pos, int seq_len) {
    // Now handled in layer_forward
    return true;
}

bool Context::ffn_forward(int layer_idx, int start_pos, int seq_len) {
    const auto& layer = model_->layers()[layer_idx];
    const auto& config = model_->config();
    int hidden_size = config.hidden_size;
    int intermediate_size = config.intermediate_size;

    // Create views for the current sequence positions
    Shape seq_shape = {1, seq_len, hidden_size};
    Tensor seq_hidden = work_hidden_.view(seq_shape);
    seq_hidden = seq_hidden.slice(0, start_pos, start_pos + seq_len);

    // Save FFN residual (post-attention hidden state)
    Tensor ffn_residual = work_qkv_.view(seq_shape);  // Reuse work_qkv_ as temporary
    ffn_residual = ffn_residual.slice(0, start_pos, start_pos + seq_len);
    ops::copy(ffn_residual, seq_hidden);

    // 1. Pre-norm: rms_norm(work_ffn_, seq_hidden, ffn_norm)
    Shape ffn_shape = {1, seq_len, intermediate_size};
    Tensor ffn_hidden = work_ffn_.view(ffn_shape);
    ffn_hidden = ffn_hidden.slice(0, start_pos, start_pos + seq_len);
    ops::rms_norm(ffn_hidden, seq_hidden, layer.ffn_norm, 1e-6f);

    // 2. Gate projection: matmul(work_ffn_, ffn_hidden, gate_proj)
    ops::matmul(ffn_hidden, ffn_hidden, layer.gate_proj, false, false);

    // 3. Up projection: matmul(work_ffn_ + offset, ffn_hidden, up_proj)
    // We need a second buffer for up projection - use a slice
    Tensor up_hidden = work_qkv_.view(ffn_shape);  // Reuse
    up_hidden = up_hidden.slice(0, start_pos, start_pos + seq_len);
    ops::matmul(up_hidden, ffn_hidden, layer.up_proj, false, false);

    // 4. SiLU: silu(ffn_hidden, ffn_hidden) - in-place on gate
    ops::silu(ffn_hidden, ffn_hidden);

    // 5. Element-wise multiply: mul(ffn_hidden, ffn_hidden, up_hidden)
    ops::mul(ffn_hidden, ffn_hidden, up_hidden);

    // 6. Down projection: matmul(seq_hidden, ffn_hidden, down_proj)
    ops::matmul(seq_hidden, ffn_hidden, layer.down_proj, false, false);

    // 7. FFN residual add: seq_hidden = seq_hidden + ffn_residual
    ops::add(seq_hidden, seq_hidden, ffn_residual);

    return true;
}

void Context::clear_kv_cache() {
    kv_cache_.clear();
}

} // namespace mtiny