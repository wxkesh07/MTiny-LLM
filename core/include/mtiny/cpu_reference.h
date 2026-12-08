#pragma once

#include "mtiny/types.h"
#include <vector>
#include <cstdint>
#include <string>

namespace mtiny {

class Model;

namespace cpu_ref {

// A self-contained F32 reference implementation of the transformer forward
// pass. Weights are dequantized to F32 once at init() and kept resident, so a
// state costs roughly 4 bytes/param of RAM.
//
// This is deliberately simple rather than fast: it exists to be correct and
// readable, and to act as the oracle for validating the Vulkan compute kernels.
class ForwardState {
public:
    ForwardState() = default;

    // Dequantize all weights from a GGUF file and allocate the KV cache.
    // The Model* is only used for config/tokenizer/chat-template — tensor
    // data is read directly from `gguf_path`, not from Model's tensors.
    // This avoids the backend dependency entirely.
    bool init_from_gguf(const std::string& gguf_path, const Model* model, int max_seq_len = 2048);

    // Forget all cached key/value state (start a fresh sequence).
    void clear_kv();

    // Advance one token to position `pos` (0-based, contiguous). Returns the
    // full vocab-size logit vector for that position.
    const std::vector<float>& forward_one(int token, int pos);

    int hidden_size() const { return hidden_; }
    int vocab_size() const { return vocab_; }
    int head_dim() const { return head_dim_; }
    int n_heads() const { return n_heads_; }
    int n_kv_heads() const { return n_kv_heads_; }

private:
    const Model* model_ = nullptr;
    bool init_ = false;

    int max_seq_len_ = 0;
    int n_layers_ = 0;
    int n_heads_ = 0;
    int n_kv_heads_ = 0;
    int hidden_ = 0;
    int intermediate_ = 0;
    int vocab_ = 0;
    int head_dim_ = 0;
    int kv_dim_ = 0;
    float eps_ = 1e-6f;
    float theta_ = 10000.0f;

    // Global weights
    std::vector<float> embd_;      // [vocab, hidden]
    std::vector<float> out_w_;     // [vocab, hidden]
    std::vector<float> out_norm_;  // [hidden]

    // Per-layer weights
    std::vector<std::vector<float>> attn_norm_, ffn_norm_;
    std::vector<std::vector<float>> q_w_, k_w_, v_w_, o_w_;
    std::vector<std::vector<float>> gate_w_, up_w_, down_w_;

    // KV cache: [n_layers][max_seq][kv_dim]
    std::vector<float> kv_k_, kv_v_;

    // Scratch
    std::vector<float> x_, xb_, xb2_, q_, attn_out_;
    std::vector<float> gate_, up_, ffn_out_;
    std::vector<float> logits_, attn_scores_;
};

} // namespace cpu_ref
} // namespace mtiny
