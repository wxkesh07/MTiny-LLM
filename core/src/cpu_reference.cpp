// MTiny-LLM — CPU reference forward pass
//
// A straightforward, obviously-correct F32 implementation of the LLaMA-family
// transformer forward pass. This exists to (a) give the project a working
// inference path today and (b) serve as the reference oracle that the Vulkan
// compute kernels are validated against.
//
// Design notes:
//   * All weights are stored row-major as [out_features, in_features], which is
//     how Model::extract_weights lays them out. Every projection is therefore
//     `x @ W^T`, i.e. matmul with trans_b.
//   * Grouped-query attention is handled explicitly: Q has n_heads heads, K/V
//     have n_kv_heads heads, and each KV head is shared by
//     (n_heads / n_kv_heads) query heads.
//   * RoPE is applied per head over head_dim, pairing element i with i + head_dim/2.
//   * KV cache is stored as [max_seq, n_kv_heads, head_dim] per layer.

#include "mtiny/cpu_reference.h"
#include "mtiny/model.h"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <map>

#include <gguf.h>
#include <ggml.h>

namespace mtiny {
namespace cpu_ref {

// Set MTINY_REF_TRACE=1 to print the magnitude of each pipeline stage, which is
// the quickest way to find where a forward pass collapses to zeros.
static bool trace_enabled() {
    static const bool on = (std::getenv("MTINY_REF_TRACE") != nullptr);
    return on;
}

static void trace_stats(const char* tag, const float* p, int n, int pos) {
    if (!trace_enabled()) return;
    float mn = p[0], mx = p[0];
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        if (p[i] < mn) mn = p[i];
        if (p[i] > mx) mx = p[i];
        ss += (double)p[i] * p[i];
    }
    std::fprintf(stderr, "[trace] pos=%d %-16s n=%6d min=%9.5f max=%9.5f rms=%9.5f\n",
                 pos, tag, n, mn, mx, std::sqrt(ss / n));
}

// ---------------------------------------------------------------------------
// Small helpers over raw F32 buffers
// ---------------------------------------------------------------------------

namespace {

// Dequantize one GGUF tensor into a fresh F32 vector (row-major, numel()).
// Source bytes are (row_len per row) * (n_rows) as stored in the file.
static bool dequant_tensor(const uint8_t* src, enum ggml_type type,
                           int64_t row_len, int64_t n_rows,
                           std::vector<float>& out) {
    if (!src) return false;
    const int64_t n = row_len * n_rows;
    out.assign((size_t)n, 0.0f);
    if (type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, (size_t)n * sizeof(float));
        return true;
    }
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) return false;
    if (type == GGML_TYPE_F16) {
        traits->to_float(src, out.data(), n);
        return true;
    }
    const size_t row_bytes = ggml_row_size(type, row_len);
    for (int64_t r = 0; r < n_rows; ++r) {
        traits->to_float(src + (size_t)r * row_bytes, out.data() + (size_t)r * row_len, row_len);
    }
    return true;
}

// y[M,N] = x[M,K] @ W[N,K]^T   (W is row-major [N,K])
void linear(const float* x, const float* w, float* y, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * K;
        float* yr = y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const float* wr = w + (size_t)n * K;
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += xr[k] * wr[k];
            yr[n] = sum;
        }
    }
}

void rms_norm(const float* x, const float* w, float* y, int H, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < H; ++i) ss += x[i] * x[i];
    const float rms = 1.0f / std::sqrt(ss / (float)H + eps);
    for (int i = 0; i < H; ++i) y[i] = x[i] * rms * w[i];
}

// Rotary embedding for a single head of length `head_dim`, at position `pos`.
// LLaMA uses "normal" RoPE: consecutive pairs (2i, 2i+1) rotate together, with
// frequency index i. This matches llama.cpp's LLAMA_ROPE_TYPE_NORM.
void rope_head(float* v, int head_dim, int pos, float theta) {
    for (int i = 0; i < head_dim; i += 2) {
        const float freq = 1.0f / std::pow(theta, (float)i / (float)head_dim);
        const float angle = (float)pos * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float a = v[i];
        const float b = v[i + 1];
        v[i]     = a * c - b * s;
        v[i + 1] = a * s + b * c;
    }
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// ForwardState
// ---------------------------------------------------------------------------

bool ForwardState::init_from_gguf(const std::string& gguf_path, const Model* model, int max_seq_len) {
    model_ = model;
    max_seq_len_ = max_seq_len;
    const ModelConfig& cfg = model->config();

    n_layers_    = cfg.n_layers;
    n_heads_     = cfg.n_heads;
    n_kv_heads_  = cfg.n_kv_heads ? cfg.n_kv_heads : cfg.n_heads;
    hidden_      = cfg.hidden_size;
    intermediate_= cfg.intermediate_size;
    vocab_       = cfg.vocab_size;
    head_dim_    = hidden_ / n_heads_;
    kv_dim_      = n_kv_heads_ * head_dim_;
    eps_         = cfg.rms_norm_eps;
    theta_       = cfg.rope_theta;

    if (n_heads_ <= 0 || head_dim_ <= 0 || hidden_ % n_heads_ != 0) return false;

    // Read every tensor straight from the GGUF file. This path is independent
    // of Model's tensor store, so no backend is required.
    struct gguf_init_params params = { /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context* gctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gctx) {
        std::fprintf(stderr, "[ref] gguf_init_from_file failed\n");
        return false;
    }
    FILE* file = std::fopen(gguf_path.c_str(), "rb");
    if (!file) { gguf_free(gctx); return false; }
    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors = gguf_get_n_tensors(gctx);

    std::map<std::string, std::vector<float>> w;  // name -> F32 row-major [n_rows, row_len]
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(gctx, i);
        if (!name) continue;
        const int64_t* ne = gguf_get_tensor_ne(gctx, i);
        const enum ggml_type type = gguf_get_tensor_type(gctx, i);
        const size_t off = gguf_get_tensor_offset(gctx, i);
        const size_t sz  = gguf_get_tensor_size(gctx, i);

        std::vector<uint8_t> raw(sz);
        std::fseek(file, (long)(data_offset + off), SEEK_SET);
        if (std::fread(raw.data(), 1, sz, file) != sz) continue;

        int64_t row_len = ne[0];
        int64_t n_rows  = 1;
        for (int d = 1; d < 4; ++d) n_rows *= ne[d];

        std::vector<float> f32;
        if (!dequant_tensor(raw.data(), type, row_len, n_rows, f32)) continue;
        w[name] = std::move(f32);
    }
    std::fclose(file);
    gguf_free(gctx);

    auto take = [&](const std::string& n) -> std::vector<float> {
        auto it = w.find(n);
        if (it == w.end()) return {};
        return std::move(it->second);
    };

    embd_     = take("token_embd.weight");
    out_w_    = take("output.weight");
    out_norm_ = take("output_norm.weight");
    if (out_w_.empty()) out_w_ = embd_;  // tied embeddings

    if ((int64_t)embd_.size() != (int64_t)vocab_ * hidden_ ||
        (int64_t)out_w_.size() != (int64_t)vocab_ * hidden_ ||
        (int64_t)out_norm_.size() != hidden_) {
        std::fprintf(stderr, "[ref] weight shape mismatch: embd=%zu out=%zu out_norm=%zu\n",
                     embd_.size(), out_w_.size(), out_norm_.size());
        return false;
    }

    attn_norm_.resize((size_t)n_layers_);
    ffn_norm_.resize((size_t)n_layers_);
    q_w_.resize(n_layers_); k_w_.resize(n_layers_); v_w_.resize(n_layers_);
    o_w_.resize(n_layers_); gate_w_.resize(n_layers_);
    up_w_.resize(n_layers_); down_w_.resize(n_layers_);

    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        attn_norm_[l] = take(p + "attn_norm.weight");
        ffn_norm_[l]  = take(p + "ffn_norm.weight");
        q_w_[l] = take(p + "attn_q.weight");
        k_w_[l] = take(p + "attn_k.weight");
        v_w_[l] = take(p + "attn_v.weight");
        o_w_[l] = take(p + "attn_output.weight");
        gate_w_[l] = take(p + "ffn_gate.weight");
        up_w_[l]   = take(p + "ffn_up.weight");
        down_w_[l] = take(p + "ffn_down.weight");

        if (attn_norm_[l].empty() || ffn_norm_[l].empty() || q_w_[l].empty() ||
            k_w_[l].empty() || v_w_[l].empty() || o_w_[l].empty() ||
            gate_w_[l].empty() || up_w_[l].empty() || down_w_[l].empty()) {
            std::fprintf(stderr, "[ref] missing weights for layer %d\n", l);
            return false;
        }
    }

    // ModelConfig does not carry the FFN width, so derive it from the gate
    // matrix: gate is [n_ff, hidden], one row per intermediate unit.
    if (intermediate_ <= 0 || (int64_t)gate_w_[0].size() != (int64_t)intermediate_ * hidden_) {
        intermediate_ = hidden_ > 0 ? (int)((int64_t)gate_w_[0].size() / hidden_) : 0;
    }
    if (intermediate_ <= 0) {
        std::fprintf(stderr, "[ref] could not determine intermediate size\n");
        return false;
    }
    if (max_seq_len_ <= 0) max_seq_len_ = 2048;

    // KV cache: [n_layers][max_seq][n_kv_heads * head_dim]
    kv_k_.assign((size_t)n_layers_ * max_seq_len_ * kv_dim_, 0.0f);
    kv_v_.assign((size_t)n_layers_ * max_seq_len_ * kv_dim_, 0.0f);

    // Scratch buffers (single set, reused — no aliasing, distinct logical roles)
    x_.resize(hidden_);
    xb_.resize(hidden_);
    xb2_.resize(hidden_);
    q_.resize(hidden_);
    attn_out_.resize(hidden_);
    gate_.resize(intermediate_);
    up_.resize(intermediate_);
    ffn_out_.resize(hidden_);
    logits_.resize(vocab_);
    attn_scores_.resize(max_seq_len_);

    if (trace_enabled()) {
        trace_stats("w.embd",     embd_.data(),     (int)embd_.size(),     -1);
        trace_stats("w.out",      out_w_.data(),    (int)out_w_.size(),    -1);
        trace_stats("w.out_norm", out_norm_.data(), (int)out_norm_.size(), -1);
        trace_stats("w.q0",       q_w_[0].data(),   (int)q_w_[0].size(),   -1);
        trace_stats("w.k0",       k_w_[0].data(),   (int)k_w_[0].size(),   -1);
        trace_stats("w.an0",      attn_norm_[0].data(), (int)attn_norm_[0].size(), -1);
    }

    init_ = true;
    return true;
}

void ForwardState::clear_kv() {
    std::fill(kv_k_.begin(), kv_k_.end(), 0.0f);
    std::fill(kv_v_.begin(), kv_v_.end(), 0.0f);
}

// Run the transformer for a single token at position `pos`.
// Returns a pointer to the vocab-size logits vector.
const std::vector<float>& ForwardState::forward_one(int token, int pos) {
    const int H = hidden_;

    // --- Embedding lookup ---
    const float* emb = embd_.data() + (size_t)token * H;
    std::copy(emb, emb + H, x_.begin());
    trace_stats("embed", x_.data(), H, pos);

    for (int l = 0; l < n_layers_; ++l) {
        // ================= Attention =================
        rms_norm(x_.data(), attn_norm_[l].data(), xb_.data(), H, eps_);
        if (l == 0) trace_stats("attn_norm", xb_.data(), H, pos);

        linear(xb_.data(), q_w_[l].data(), q_.data(),     1, H,     H);
        linear(xb_.data(), k_w_[l].data(), xb2_.data(),   1, H, kv_dim_);
        if (l == 0) {
            trace_stats("q", q_.data(), H, pos);
            trace_stats("k", xb2_.data(), kv_dim_, pos);
        }

        // v goes straight into its KV slot
        float* k_slot = kv_k_.data() + ((size_t)l * max_seq_len_ + pos) * kv_dim_;
        float* v_slot = kv_v_.data() + ((size_t)l * max_seq_len_ + pos) * kv_dim_;
        std::memcpy(k_slot, xb2_.data(), (size_t)kv_dim_ * sizeof(float));
        linear(xb_.data(), v_w_[l].data(), v_slot,        1, H, kv_dim_);

        // RoPE on Q (per head) and K (per KV head)
        for (int h = 0; h < n_heads_; ++h) {
            rope_head(q_.data() + (size_t)h * head_dim_, head_dim_, pos, theta_);
        }
        for (int h = 0; h < n_kv_heads_; ++h) {
            rope_head(k_slot + (size_t)h * head_dim_, head_dim_, pos, theta_);
        }

        // Attention: for each query head, attend over all KV heads' shared slots.
        const int q_per_kv = n_heads_ / n_kv_heads_;
        const int seq_len = pos + 1;
        const float scale = 1.0f / std::sqrt((float)head_dim_);

        for (int h = 0; h < n_heads_; ++h) {
            const int kv_h = h / q_per_kv;  // which KV head this query head uses
            const float* qh = q_.data() + (size_t)h * head_dim_;

            // scores over [0, pos]
            float max_score = -INFINITY;
            for (int t = 0; t < seq_len; ++t) {
                const float* kt = kv_k_.data() +
                    ((size_t)l * max_seq_len_ + t) * kv_dim_ +
                    (size_t)kv_h * head_dim_;
                float dot = 0.0f;
                for (int d = 0; d < head_dim_; ++d) dot += qh[d] * kt[d];
                dot *= scale;
                attn_scores_[t] = dot;
                if (dot > max_score) max_score = dot;
            }

            // softmax
            float sum = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                attn_scores_[t] = std::exp(attn_scores_[t] - max_score);
                sum += attn_scores_[t];
            }
            const float inv_sum = 1.0f / sum;

            // weighted sum of V
            float* out_h = attn_out_.data() + (size_t)h * head_dim_;
            std::fill(out_h, out_h + head_dim_, 0.0f);
            for (int t = 0; t < seq_len; ++t) {
                const float w = attn_scores_[t] * inv_sum;
                const float* vt = kv_v_.data() +
                    ((size_t)l * max_seq_len_ + t) * kv_dim_ +
                    (size_t)kv_h * head_dim_;
                for (int d = 0; d < head_dim_; ++d) out_h[d] += w * vt[d];
            }
        }

        // output projection + residual
        if (l == 0) trace_stats("attn_out", attn_out_.data(), H, pos);
        linear(attn_out_.data(), o_w_[l].data(), xb2_.data(), 1, H, H);
        for (int i = 0; i < H; ++i) x_[i] += xb2_[i];
        if (l == 0) trace_stats("post_attn", x_.data(), H, pos);

        // ================= FFN =================
        rms_norm(x_.data(), ffn_norm_[l].data(), xb_.data(), H, eps_);
        linear(xb_.data(), gate_w_[l].data(), gate_.data(), 1, H, intermediate_);
        linear(xb_.data(), up_w_[l].data(),   up_.data(),   1, H, intermediate_);

        // SiLU(gate) * up
        for (int i = 0; i < intermediate_; ++i) {
            const float g = gate_[i];
            const float s = g / (1.0f + std::exp(-g));
            gate_[i] = s * up_[i];
        }

        linear(gate_.data(), down_w_[l].data(), ffn_out_.data(), 1, intermediate_, H);
        for (int i = 0; i < H; ++i) x_[i] += ffn_out_[i];
        if (l == 0) {
            trace_stats("gate", gate_.data(), intermediate_, pos);
            trace_stats("post_ffn", x_.data(), H, pos);
        }
    }

    // --- Final norm + output projection (LM head) ---
    trace_stats("final_x", x_.data(), H, pos);
    rms_norm(x_.data(), out_norm_.data(), xb_.data(), H, eps_);
    trace_stats("final_norm", xb_.data(), H, pos);
    linear(xb_.data(), out_w_.data(), logits_.data(), 1, H, vocab_);
    trace_stats("logits", logits_.data(), vocab_, pos);
    return logits_;
}

} // namespace cpu_ref
} // namespace mtiny
