// Ground-truth check: run llama.cpp's own forward pass and print the argmax
// token for a prompt, so the MTiny reference path can be compared against it.

#include "llama.h"
#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <prompt>\n", argv[0]);
        return 1;
    }
    const char* path = argv[1];
    const std::string prompt = argv[2];

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(path, mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }

    const llama_vocab* vocab = llama_model_get_vocab(model);

    // Print the hyperparameters the MTiny reference path needs, so hardcoded
    // defaults can be checked against the model's real values.
    {
        gguf_init_params gp{false, nullptr};
        gguf_context* g = gguf_init_from_file(path, gp);
        if (g) {
            const char* keys[] = {
                "llama.rms_norm_eps", "llama.rope.freq_base",
                "llama.feed_forward_length", "llama.attention.head_count",
                "llama.attention.head_count_kv", "llama.embedding_length",
                "llama.block_count"
            };
            for (const char* k : keys) {
                int i = gguf_find_key(g, k);
                if (i < 0) { std::printf("meta %s = <missing>\n", k); continue; }
                enum gguf_type t = gguf_get_kv_type(g, i);
                if (t == GGUF_TYPE_FLOAT32) std::printf("meta %s = %g\n", k, gguf_get_val_f32(g, i));
                else if (t == GGUF_TYPE_FLOAT64) std::printf("meta %s = %g\n", k, gguf_get_val_f64(g, i));
                else if (t == GGUF_TYPE_UINT32) std::printf("meta %s = %u\n", k, gguf_get_val_u32(g, i));
                else if (t == GGUF_TYPE_INT32) std::printf("meta %s = %d\n", k, gguf_get_val_i32(g, i));
                else std::printf("meta %s = (type %d)\n", k, (int)t);
            }
            gguf_free(g);
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "ctx failed\n"); return 1; }

    // Chat-format the prompt the same way the MTiny driver does.
    std::string text;
    int kv = -1;
    {
        // Build tinyllama chat formatting directly.
        text = "<|user|>\n" + prompt + "<|assistant|>";
    }

    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int)text.size(),
                           toks.data(), (int)toks.size(), true, true);
    if (n < 0) { std::fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(n);

    std::printf("prompt tokens:");
    for (auto t : toks) std::printf(" %d", t);
    std::printf("\n");

    llama_batch batch = llama_batch_init((int)toks.size(), 0, 1);
    for (int i = 0; i < n; ++i) {
        batch.token[i]    = toks[i];
        batch.pos[i]      = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]   = (i == n - 1) ? 1 : 0;
    }
    batch.n_tokens = n;

    if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }

    const float* logits = llama_get_logits_ith(ctx, n - 1);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    std::printf("llama.cpp top-5:");
    for (int i = 0; i < 5; ++i) {
        char buf[256];
        int k = llama_token_to_piece(vocab, idx[i], buf, sizeof(buf), 0, false);
        std::string piece = (k > 0) ? std::string(buf, k) : std::string();
        std::string esc;
        for (char c : piece) {
            if (c == '\n') esc += "\\n";
            else if (c == '\r') esc += "\\r";
            else esc += c;
        }
        std::printf(" %d(%.3f)[%s]", idx[i], logits[idx[i]], esc.c_str());
    }
    std::printf("\n");

    // Greedy decode a few tokens through llama.cpp for the text answer.
    int cur = idx[0];
    std::printf("llama.cpp greedy: ");
    for (int step = 0; step < 16; ++step) {
        char buf[256];
        int k = llama_token_to_piece(vocab, cur, buf, sizeof(buf), 0, false);
        if (k > 0) std::fwrite(buf, 1, k, stdout);
        if (cur == llama_vocab_eos(vocab)) break;

        llama_batch b2 = llama_batch_init(1, 0, 1);
        b2.token[0] = cur;
        b2.pos[0] = n + step;
        b2.n_seq_id[0] = 1;
        b2.seq_id[0][0] = 0;
        b2.logits[0] = 1;
        b2.n_tokens = 1;
        if (llama_decode(ctx, b2) != 0) break;
        const float* lg = llama_get_logits_ith(ctx, 0);
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[best]) best = i;
        cur = best;
        llama_batch_free(b2);
    }
    std::printf("\n");

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
