// MTiny-LLM — reference inference driver
//
// Exercises cpu_ref::ForwardState end to end: load a GGUF, apply the chat
// template, tokenize, then run the F32 reference forward pass in a greedy
// decode loop. This is the correctness oracle — it deliberately avoids the
// Vulkan backend and Context so that a failure here is unambiguously a bug in
// the transformer math, not in the compute plumbing.

#include "mtiny/cpu_reference.h"
#include "mtiny/model.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace mtiny;

static int argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < (int)v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

// Deterministic-ish sampler: temperature 0 => greedy, otherwise top-k + top-p.
static int sample(const std::vector<float>& logits, float temperature,
                  int top_k, float top_p, std::mt19937& rng) {
    if (temperature <= 0.0f) return argmax(logits);

    std::vector<std::pair<float, int>> sorted(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) sorted[i] = {logits[i], (int)i};
    std::partial_sort(sorted.begin(),
                      sorted.begin() + std::min<size_t>(top_k, sorted.size()),
                      sorted.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    sorted.resize(std::min<size_t>(top_k, sorted.size()));

    // softmax over the top-k, scaled by temperature
    const float maxv = sorted[0].first;
    float sum = 0.0f;
    for (auto& p : sorted) {
        p.first = std::exp((p.first - maxv) / temperature);
        sum += p.first;
    }
    for (auto& p : sorted) p.first /= sum;

    // top-p cutoff
    float cum = 0.0f;
    size_t cutoff = sorted.size();
    for (size_t i = 0; i < sorted.size(); ++i) {
        cum += sorted[i].first;
        if (cum >= top_p) { cutoff = i + 1; break; }
    }
    sorted.resize(cutoff);

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float c = 0.0f;
    for (const auto& p : sorted) {
        c += p.first;
        if (r <= c) return p.second;
    }
    return sorted.back().second;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [prompt] [max_tokens] [temperature]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string prompt = (argc >= 3) ? argv[2] : "Hello";
    const int max_tokens = (argc >= 4) ? std::atoi(argv[3]) : 64;
    const float temperature = (argc >= 5) ? std::atof(argv[4]) : 0.0f;

    // Load the model. The backend argument is only used for tokenizer/GGUF
    // plumbing here; pass nullptr so no GPU buffers are allocated.
    Model model;
    if (!model.load_from_gguf(model_path, nullptr)) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    const ModelConfig& cfg = model.config();
    std::printf("Model: %d layers, %d heads (%d kv), hidden=%d, vocab=%d, head_dim=%d\n",
                cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.hidden_size,
                cfg.vocab_size, cfg.hidden_size / cfg.n_heads);

    cpu_ref::ForwardState state;
    if (!state.init_from_gguf(model_path, &model, std::min(cfg.max_seq_len, 2048))) {
        std::fprintf(stderr, "Failed to init reference forward state\n");
        return 1;
    }

    // Apply chat template if the model ships one.
    std::string formatted = prompt;
    if (!model.chat_template().empty()) {
        formatted = model.apply_chat_template({{"user", prompt}}, true);
        std::printf("--- formatted prompt ---\n%s\n------------------------\n", formatted.c_str());
    }

    std::vector<int> tokens = model.tokenize(formatted, true);
    if (tokens.empty()) {
        std::fprintf(stderr, "Tokenization produced no tokens\n");
        return 1;
    }
    std::printf("Prompt: %zu tokens\n", tokens.size());

    if (std::getenv("MTINY_DEBUG_LOGITS")) {
        std::fprintf(stderr, "[debug] prompt token ids:");
        for (int t : tokens) std::fprintf(stderr, " %d", t);
        std::fprintf(stderr, "\n[debug] prompt roundtrip: [%s]\n", model.detokenize(tokens).c_str());
    }

    const int eos = model.eos_token();
    const int bos = model.bos_token();

    // Prefill: run every prompt token through the forward pass.
    const std::vector<float>* logits = nullptr;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < tokens.size(); ++i) {
        logits = &state.forward_one(tokens[i], (int)i);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("Prefill: %.1f ms (%.2f tok/s)\n", prefill_ms, tokens.size() / (prefill_ms / 1000.0));

    if (std::getenv("MTINY_DEBUG_LOGITS")) {
        // Distribution of the final prefill logits — a healthy model has a
        // spread of comparable magnitudes and a clear argmax.
        float mn = logits->at(0), mx = logits->at(0);
        double sum = 0.0;
        for (float v : *logits) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; }
        std::fprintf(stderr, "[debug] logits: min=%.4f max=%.4f mean=%.6f argmax=%d\n",
                     mn, mx, sum / logits->size(), argmax(*logits));
        std::fprintf(stderr, "[debug] logits[0..9]:");
        for (int i = 0; i < 10; ++i) std::fprintf(stderr, " %.4f", logits->at(i));
        std::fprintf(stderr, "\n[debug] top-5:");
        std::vector<int> idx(logits->size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int a, int b) { return logits->at(a) > logits->at(b); });
        for (int i = 0; i < 5; ++i)
            std::fprintf(stderr, " %d(%.3f)", idx[i], logits->at(idx[i]));
        std::fprintf(stderr, "\n");
    }

    // Decode.
    std::mt19937 rng(1234);
    std::vector<int> generated;
    int pos = (int)tokens.size();

    auto d0 = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < max_tokens; ++step) {
        int next = sample(*logits, temperature, 40, 0.9f, rng);
        if (next == eos) break;
        if (next == bos) continue;  // skip stray BOS
        generated.push_back(next);

        // stream the piece as it is produced
        std::string piece = model.token_to_piece(next);
        if (std::getenv("MTINY_DEBUG_TOKENS")) {
            std::fprintf(stderr, "[debug] step=%d next=%d piece=[%s]\n", step, next, piece.c_str());
        }
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);

        logits = &state.forward_one(next, pos);
        ++pos;
    }
    if (const char* dbg = std::getenv("MTINY_DEBUG_TOKENS")) {
        (void)dbg;
        std::fprintf(stderr, "\n[debug] generated token ids:");
        for (int t : generated) std::fprintf(stderr, " %d", t);
        std::fprintf(stderr, "\n");
    }
    auto d1 = std::chrono::high_resolution_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
    const double tps = generated.empty() ? 0.0 : generated.size() / (decode_ms / 1000.0);

    std::printf("\n---\nGenerated %zu tokens in %.1f ms (%.2f tok/s)\n",
                generated.size(), decode_ms, tps);
    return 0;
}
