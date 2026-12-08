#include "mtiny/context.h"
#include "mtiny/model.h"
#include "mtiny/backend.h"
#include "mtiny/tensor.h"
#include <chrono>
#include <random>
#include <algorithm>
#include <cstdint>
#include <llama.h>
#include <ggml.h>  // For ggml_fp16_t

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
    int n_kv_heads = config.n_kv_heads ? config.n_kv_heads : config.n_heads;
    int kv_head_dim = config.hidden_size / n_kv_heads;
    int kv_dim = n_kv_heads * kv_head_dim;
    int qkv_total = config.hidden_size + 2 * kv_dim;
    Shape qkv_shape = {max_batch, max_seq_len, qkv_total};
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
    printf("[MTiny] generate: prompt_len=%zu, max_tokens=%d\n", prompt.size(), config.max_tokens);
    fflush(stdout);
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

    printf("[MTiny] generate: calling forward for prompt\n");
    fflush(stdout);
    if (!forward(prompt, 0, nullptr)) {
        printf("[MTiny] generate: forward failed\n");
        fflush(stdout);
        return {};
    }
    printf("[MTiny] generate: prompt forward done\n");
    fflush(stdout);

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

    printf("[MTiny] forward: start_pos=%d, seq_len=%d\n", start_pos, seq_len);
    fflush(stdout);

    // ========== Embedding Lookup ==========
    // work_hidden_[start_pos:start_pos+seq_len] = token_embd[input_ids]
    // For now, use a simple CPU fallback
    printf("[MTiny] forward: embedding lookup\n");
    fflush(stdout);
    {
        // Map the embedding table and work_hidden (both F16, stored as uint16_t)
        // Use get_weight_mutable for mutable access
        Tensor& token_embd_tensor = model_->get_weight_mutable("token_embd.weight");
        ggml_fp16_t* token_embd = static_cast<ggml_fp16_t*>(token_embd_tensor.map());
        ggml_fp16_t* work_hidden = static_cast<ggml_fp16_t*>(work_hidden_.map());

        // Debug: print tensor info
        if (start_pos == 0 && seq_len > 0) {
            printf("[MTiny] forward: token_embd_tensor: buffer_=%p, backend_=%p, offset_=%zu, shape=[%lld,%lld], dtype=%d\n",
                   token_embd_tensor.buffer(), token_embd_tensor.backend(), token_embd_tensor.offset(),
                   (long long)token_embd_tensor.shape()[0], (long long)token_embd_tensor.shape()[1],
                   (int)token_embd_tensor.dtype());
            fflush(stdout);
        }

        if (token_embd && work_hidden) {
            // Debug: check embedding table
            if (start_pos == 0 && seq_len > 0) {
                printf("[MTiny] forward: token_embd[0] sample: ");
                for (int i = 0; i < 10; ++i) {
                    printf("%.4f ", ggml_fp16_to_fp32(token_embd[i]));
                }
                printf("\n");
                fflush(stdout);
            }

            for (int i = 0; i < seq_len; ++i) {
                int token_id = input_ids[i];
                if (token_id >= 0 && token_id < config.vocab_size) {
                    const ggml_fp16_t* src = token_embd + token_id * hidden_size;
                    ggml_fp16_t* dst = work_hidden + (start_pos + i) * hidden_size;
                    // Debug: print first few elements of src for first token
                    if (start_pos == 0 && i == 0) {
                        printf("[MTiny] forward: token_id=%d, src[0..9]: ", token_id);
                        for (int j = 0; j < 10; ++j) {
                            printf("%.4f ", ggml_fp16_to_fp32(src[j]));
                        }
                        printf("\n");
                        fflush(stdout);
                    }
                    std::memcpy(dst, src, hidden_size * sizeof(ggml_fp16_t));
                }
            }

            // Debug: check work_hidden after embedding
            if (start_pos == 0 && seq_len > 0) {
                printf("[MTiny] forward: work_hidden[0] sample: ");
                for (int i = 0; i < 10; ++i) {
                    printf("%.4f ", ggml_fp16_to_fp32(work_hidden[i]));
                }
                printf("\n");
                fflush(stdout);
            }
        } else {
            printf("[MTiny] forward: ERROR - map failed! token_embd=%p, work_hidden=%p\n", token_embd, work_hidden);
            fflush(stdout);
        }
        token_embd_tensor.unmap();
        work_hidden_.unmap();
    }
    printf("[MTiny] forward: embedding done\n");
    fflush(stdout);

    // ========== Layer Forward ==========
    for (int layer_idx = 0; layer_idx < config.n_layers; ++layer_idx) {
        printf("[MTiny] forward: layer %d\n", layer_idx);
        fflush(stdout);
        if (!layer_forward(layer_idx, start_pos, seq_len)) return false;
        printf("[MTiny] forward: layer %d done\n", layer_idx);
        fflush(stdout);
    }

    // Update KV cache length
    kv_cache_.current_seq_len = start_pos + seq_len;

    // ========== Output Norm ==========
    // rms_norm(work_hidden_, output_norm) - only last position for generation
    {
        // Slice the last position from work_hidden_ first, then view
        // work_hidden_ shape: {max_batch, max_seq_len, hidden_size}
        // Slice on dim 1 (sequence dimension) to get last position
        Tensor last_hidden = work_hidden_.slice(1, start_pos + seq_len - 1, start_pos + seq_len);
        // Now view as {1, hidden_size}
        last_hidden = last_hidden.view({1, hidden_size});

        Tensor last_out = work_hidden_.slice(1, start_pos + seq_len - 1, start_pos + seq_len);
        last_out = last_out.view({1, hidden_size});

        // Use mutable access for output_norm weight
        Tensor& output_norm_tensor = model_->get_weight_mutable("output_norm.weight");
        ops::rms_norm(last_out, last_hidden, output_norm_tensor, 1e-6f);
    }

    // ========== Output Projection ==========
    // matmul(work_logits_, work_hidden_, output_weight) - only last position
    {
        printf("[MTiny] forward: work_logits_ dtype=%d, work_hidden_ dtype=%d\n", (int)work_logits_.dtype(), (int)work_hidden_.dtype());
        fflush(stdout);

        // Slice the last position from work_hidden_ first (dim 1 is sequence), then view
        Tensor last_hidden = work_hidden_.slice(1, start_pos + seq_len - 1, start_pos + seq_len);
        last_hidden = last_hidden.view({1, hidden_size});
        printf("[MTiny] forward: last_hidden slice+view dtype=%d\n", (int)last_hidden.dtype());
        fflush(stdout);

        // work_logits_ shape: {max_batch, max_seq_len, vocab_size}
        Tensor last_logits = work_logits_.slice(1, start_pos + seq_len - 1, start_pos + seq_len);
        printf("[MTiny] forward: last_logits after slice: dtype=%d, ndim=%d, shape=[", (int)last_logits.dtype(), (int)last_logits.shape().ndim);
        for (int i = 0; i < last_logits.shape().ndim; ++i) {
            printf("%lld%s", (long long)last_logits.shape()[i], i+1 < last_logits.shape().ndim ? "," : "");
        }
        printf("]\n");
        fflush(stdout);
        last_logits = last_logits.view({1, config.vocab_size});
        printf("[MTiny] forward: last_logits after view: dtype=%d, ndim=%d, shape=[", (int)last_logits.dtype(), (int)last_logits.shape().ndim);
        for (int i = 0; i < last_logits.shape().ndim; ++i) {
            printf("%lld%s", (long long)last_logits.shape()[i], i+1 < last_logits.shape().ndim ? "," : "");
        }
        printf("]\n");
        fflush(stdout);

        // Use mutable access for output weight
        Tensor& output_tensor = model_->get_weight_mutable("output.weight");
        printf("[MTiny] forward: calling output projection matmul (last_logits dtype=%d, last_hidden dtype=%d, output_tensor dtype=%d)\n",
               (int)last_logits.dtype(), (int)last_hidden.dtype(), (int)output_tensor.dtype());
        printf("[MTiny] forward: last_logits dtype_ directly=%d, last_logits.shape().ndim=%d, last_logits ptr=%p\n",
               (int)last_logits.dtype(), (int)last_logits.shape().ndim, &last_logits);
        fflush(stdout);
        ops::matmul(last_logits, last_hidden, output_tensor, false, false);
        printf("[MTiny] forward: output projection matmul returned\n");
        fflush(stdout);
    }

    if (logits_out) {
        work_logits_.copy_to_host(logits_out, work_logits_.bytes());
    }

    // Debug: print first few logits
    static int forward_count = 0;
    if (forward_count < 2) {
        float* logits = static_cast<float*>(work_logits_.map());
        if (logits) {
            int vocab_size = model_->config().vocab_size;
            printf("[MTiny] forward: logits (last pos) sample: ");
            for (int i = 0; i < 10; ++i) {
                printf("%.4f ", logits[i]);
            }
            printf("\n");
            fflush(stdout);
            work_logits_.unmap();
        }

        // Check last_hidden
        ggml_fp16_t* hidden = static_cast<ggml_fp16_t*>(work_hidden_.map());
        if (hidden) {
            int hidden_size = model_->config().hidden_size;
            printf("[MTiny] forward: last_hidden sample: ");
            for (int i = 0; i < 10; ++i) {
                printf("%.4f ", ggml_fp16_to_fp32(hidden[i]));
            }
            printf("\n");
            fflush(stdout);
            work_hidden_.unmap();
        }

        // Check output.weight
        Tensor& output_tensor = model_->get_weight_mutable("output.weight");
        ggml_fp16_t* output_w = static_cast<ggml_fp16_t*>(output_tensor.map());
        if (output_w) {
            printf("[MTiny] forward: output.weight sample: ");
            for (int i = 0; i < 10; ++i) {
                printf("%.4f ", ggml_fp16_to_fp32(output_w[i]));
            }
            printf("\n");
            fflush(stdout);
            output_tensor.unmap();
        }

        forward_count++;
    }

    return true;
}

bool Context::layer_forward(int layer_idx, int start_pos, int seq_len) {
    const Model::LayerWeights& layer = model_->layers()[layer_idx];
    const auto& config = model_->config();
    int hidden_size = config.hidden_size;
    int n_heads = config.n_heads;
    int n_kv_heads = config.n_kv_heads ? config.n_kv_heads : n_heads;
    int head_dim = hidden_size / n_heads;
    // GQA shares heads, not dimensions: every head (query or kv) is head_dim wide.
    // K/V therefore hold n_kv_heads * head_dim values, not hidden_size.
    int kv_head_dim = head_dim;

    // Create views for the current sequence positions
    // work_hidden_ shape: {max_batch, max_seq_len, hidden_size}
    // Slice on dim 1 (sequence dimension) to get [start_pos, start_pos + seq_len]
    Tensor seq_hidden = work_hidden_.slice(1, start_pos, start_pos + seq_len);
    // View as {1, seq_len, hidden_size}
    seq_hidden = seq_hidden.view({1, seq_len, hidden_size});

    // Save attention residual (input to attention block)
    Tensor attn_residual = work_qkv_.slice(1, start_pos, start_pos + seq_len);
    attn_residual = attn_residual.view({1, seq_len, hidden_size});
    ops::copy(attn_residual, seq_hidden);

    // ========== Attention Block ==========
    // 1. Pre-norm: rms_norm(work_hidden_, attn_norm)
    Tensor normed = work_ffn_.slice(1, start_pos, start_pos + seq_len);
    normed = normed.view({1, seq_len, hidden_size});  // Reuse work_ffn_ as temporary
    ops::rms_norm(normed, seq_hidden, *layer.attn_norm, 1e-6f);

    // 2. QKV projection - GQA: Q has hidden_size, K/V have n_kv_heads * kv_head_dim
    int kv_dim = n_kv_heads * kv_head_dim;
    int qkv_total = hidden_size + 2 * kv_dim;
    // work_qkv_ shape: {max_batch, max_seq_len, qkv_total}
    Tensor qkv = work_qkv_.slice(1, start_pos, start_pos + seq_len);
    qkv = qkv.view({1, seq_len, qkv_total});

    // Q projection: slice last dimension [0, hidden_size]
    Tensor q_view = qkv.slice(2, 0, hidden_size);
    ops::matmul(q_view, normed, *layer.q_proj, false, false);

    // K projection: slice last dimension [hidden_size, hidden_size + kv_dim]
    Tensor k_view = qkv.slice(2, hidden_size, hidden_size + kv_dim);
    ops::matmul(k_view, normed, *layer.k_proj, false, false);

    // V projection: slice last dimension [hidden_size + kv_dim, qkv_total]
    Tensor v_view = qkv.slice(2, hidden_size + kv_dim, qkv_total);
    ops::matmul(v_view, normed, *layer.v_proj, false, false);

    // 3. Apply RoPE to Q and K
    float rope_theta = config.rope_theta;
    ops::rope(q_view, q_view, start_pos, hidden_size, rope_theta);
    ops::rope(k_view, k_view, start_pos, kv_dim, rope_theta);

    // 4. Update KV Cache
    // Get KV cache for this layer
    auto& layer_kv = kv_cache_.layers[layer_idx];

    // Copy current K/V to cache at position start_pos
    for (int s = 0; s < seq_len; ++s) {
        int cache_pos = start_pos + s;
        if (cache_pos >= kv_cache_.max_seq_len) break;

        // Copy K: k_view[:, s, :] -> layer_kv.k[:, cache_pos, :, :]
        Tensor k_src = k_view.view({1, seq_len, n_kv_heads, kv_head_dim});
        k_src = k_src.slice(1, s, s + 1);
        Tensor k_dst = layer_kv.k.view({1, kv_cache_.max_seq_len, n_kv_heads, kv_head_dim});
        k_dst = k_dst.slice(1, cache_pos, cache_pos + 1);
        printf("[MTiny] KV copy K: s=%d, k_src shape=[%lld,%lld,%lld,%lld], k_dst shape=[%lld,%lld,%lld,%lld]\n",
               s, k_src.shape()[0], k_src.shape()[1], k_src.shape()[2], k_src.shape()[3],
               k_dst.shape()[0], k_dst.shape()[1], k_dst.shape()[2], k_dst.shape()[3]);
        fflush(stdout);
        ops::copy(k_dst, k_src);
        printf("[MTiny] KV copy K done\n");
        fflush(stdout);

        // Copy V: v_view[:, s, :] -> layer_kv.v[:, cache_pos, :, :]
        Tensor v_src = v_view.view({1, seq_len, n_kv_heads, kv_head_dim});
        v_src = v_src.slice(1, s, s + 1);
        Tensor v_dst = layer_kv.v.view({1, kv_cache_.max_seq_len, n_kv_heads, kv_head_dim});
        v_dst = v_dst.slice(1, cache_pos, cache_pos + 1);
        printf("[MTiny] KV copy V: s=%d, v_src shape=[%lld,%lld,%lld,%lld], v_dst shape=[%lld,%lld,%lld,%lld]\n",
               s, v_src.shape()[0], v_src.shape()[1], v_src.shape()[2], v_src.shape()[3],
               v_dst.shape()[0], v_dst.shape()[1], v_dst.shape()[2], v_dst.shape()[3]);
        fflush(stdout);
        ops::copy(v_dst, v_src);
        printf("[MTiny] KV copy V done\n");
        fflush(stdout);
    }

    // 5. Attention scores with full KV cache
    int kv_seq_len = start_pos + seq_len;
    // work_attn_out_ shape: {max_batch, max_seq_len, max_seq_len}
    Tensor scores = work_attn_out_.slice(1, start_pos, start_pos + seq_len);
    scores = scores.view({1, seq_len, kv_seq_len});

    // Get full K from cache - use kv_head_dim for K/V
    // layer_kv.k shape: {max_batch, max_seq_len, n_kv_heads, kv_head_dim}
    Tensor k_cache = layer_kv.k.slice(1, 0, kv_seq_len);
    k_cache = k_cache.view({1, kv_seq_len, n_kv_heads, kv_head_dim});

    float scale = 1.0f / std::sqrt(static_cast<float>(kv_head_dim));

    // For GQA: Q has n_heads heads, K/V have n_kv_heads heads
    // We need to repeat K/V for each Q head group
    // For now, assume n_heads == n_kv_heads (no GQA)
    // If GQA, we'd need to reshape Q to [B, S, n_kv_heads, q_heads_per_kv, head_dim]
    // and repeat K/V accordingly
    int q_heads_per_kv = n_heads / n_kv_heads;
    printf("[MTiny] layer_forward: q_heads_per_kv=%d, n_heads=%d, n_kv_heads=%d, head_dim=%d, kv_head_dim=%d\n",
           q_heads_per_kv, n_heads, n_kv_heads, head_dim, kv_head_dim);
    fflush(stdout);

    // Reshape Q and K for attention_scores (expects [B, S, H])
    // Q: [1, seq_len, n_kv_heads * head_dim * q_heads_per_kv] = [1, seq_len, hidden_size]
    // K: [1, kv_seq_len, n_kv_heads * kv_head_dim] = [1, kv_seq_len, n_kv_heads * (hidden_size/n_kv_heads)] = [1, kv_seq_len, hidden_size]
    Tensor q_reshaped = q_view.view({1, seq_len, n_kv_heads * q_heads_per_kv * head_dim});
    Tensor k_reshaped = k_cache.view({1, kv_seq_len, n_kv_heads * kv_head_dim});
    printf("[MTiny] layer_forward: calling attention_scores\n");
    fflush(stdout);
    ops::attention_scores(scores, q_reshaped, k_reshaped, scale);
    printf("[MTiny] layer_forward: attention_scores done\n");
    fflush(stdout);

    // 6. Softmax
    printf("[MTiny] layer_forward: calling attention_softmax\n");
    fflush(stdout);
    ops::attention_softmax(scores, scores, nullptr);
    printf("[MTiny] layer_forward: attention_softmax done\n");
    fflush(stdout);

    // 7. Attention output with full V cache
    // layer_kv.v shape: {max_batch, max_seq_len, n_kv_heads, kv_head_dim}
    Tensor v_cache = layer_kv.v.slice(1, 0, kv_seq_len);
    v_cache = v_cache.view({1, kv_seq_len, n_kv_heads, kv_head_dim});
    printf("[MTiny] layer_forward: calling attention_output\n");
    fflush(stdout);
    ops::attention_output(seq_hidden, scores, v_cache);
    printf("[MTiny] layer_forward: attention_output done\n");
    fflush(stdout);

    // 8. Output projection: matmul(work_hidden_, work_hidden_, o_proj)
    printf("[MTiny] layer_forward: calling o_proj matmul\n");
    fflush(stdout);
    ops::matmul(seq_hidden, seq_hidden, *layer.o_proj, false, false);
    printf("[MTiny] layer_forward: o_proj matmul done\n");
    fflush(stdout);

    // 9. Attention residual add: seq_hidden = seq_hidden + attn_residual
    printf("[MTiny] layer_forward: calling add\n");
    fflush(stdout);
    ops::add(seq_hidden, seq_hidden, attn_residual);
    printf("[MTiny] layer_forward: add done\n");
    fflush(stdout);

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
    // work_hidden_ shape: {max_batch, max_seq_len, hidden_size}
    Tensor seq_hidden = work_hidden_.slice(1, start_pos, start_pos + seq_len);
    seq_hidden = seq_hidden.view({1, seq_len, hidden_size});

    // Save FFN residual (post-attention hidden state)
    Tensor ffn_residual = work_qkv_.slice(1, start_pos, start_pos + seq_len);
    ffn_residual = ffn_residual.view({1, seq_len, hidden_size});
    ops::copy(ffn_residual, seq_hidden);

    // 1. Pre-norm: rms_norm(work_ffn_, seq_hidden, ffn_norm)
    // work_ffn_ shape: {max_batch, max_seq_len, intermediate_size}
    Tensor ffn_hidden = work_ffn_.slice(1, start_pos, start_pos + seq_len);
    ffn_hidden = ffn_hidden.view({1, seq_len, intermediate_size});
    const Tensor& ffn_norm_weight = *layer.ffn_norm;
    ops::rms_norm(ffn_hidden, seq_hidden, ffn_norm_weight, 1e-6f);

    // 2. Gate projection: matmul(work_ffn_, ffn_hidden, gate_proj)
    const Tensor& gate_proj_weight = *layer.gate_proj;
    ops::matmul(ffn_hidden, ffn_hidden, gate_proj_weight, false, false);

    // 3. Up projection: matmul(work_ffn_ + offset, ffn_hidden, up_proj)
    // We need a second buffer for up projection - use a slice
    Tensor up_hidden = work_qkv_.slice(1, start_pos, start_pos + seq_len);
    up_hidden = up_hidden.view({1, seq_len, intermediate_size});
    const Tensor& up_proj_weight = *layer.up_proj;
    ops::matmul(up_hidden, ffn_hidden, up_proj_weight, false, false);

    // 4. SiLU: silu(ffn_hidden, ffn_hidden) - in-place on gate
    ops::silu(ffn_hidden, ffn_hidden);

    // 5. Element-wise multiply: mul(ffn_hidden, ffn_hidden, up_hidden)
    ops::mul(ffn_hidden, ffn_hidden, up_hidden);

    // 6. Down projection: matmul(seq_hidden, ffn_hidden, down_proj)
    const Tensor& down_proj_weight = *layer.down_proj;
    ops::matmul(seq_hidden, ffn_hidden, down_proj_weight, false, false);

    // 7. FFN residual add: seq_hidden = seq_hidden + ffn_residual
    ops::add(seq_hidden, seq_hidden, ffn_residual);

    return true;
}

void Context::clear_kv_cache() {
    kv_cache_.clear();
}

} // namespace mtiny