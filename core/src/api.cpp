#include "mtiny/api.h"
#include "mtiny/backend.h"
#include "mtiny/model.h"
#include "mtiny/context.h"
#include "mtiny/cpu/cpu_backend.h"
#include <mutex>
#include <vector>
#include <cstdarg>
#include <cstdio>
#include <llama.h>

namespace mtiny {

static std::mutex g_init_mutex;
static bool g_initialized = false;
static LogCallback g_log_callback = nullptr;
static void* g_log_user_data = nullptr;

static void log(LogLevel level, const char* fmt, ...) {
    if (g_log_callback) {
        char buf[1024];
        va_list args;
        va_start(args, fmt);
        vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        g_log_callback(level, buf, g_log_user_data);
    }
}

Error initialize() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (g_initialized) return Error::SUCCESS;

    llama_backend_init();
    g_initialized = true;
    log(LogLevel::INFO, "MTiny-LLM initialized v%d.%d.%d", version().major, version().minor, version().patch);
    return Error::SUCCESS;
}

void shutdown() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (!g_initialized) return;

    llama_backend_free();
    g_initialized = false;
    log(LogLevel::INFO, "MTiny-LLM shutdown");
}

bool is_initialized() {
    return g_initialized;
}

void set_log_callback(LogCallback callback, void* user_data) {
    g_log_callback = callback;
    g_log_user_data = user_data;
}

std::vector<BackendType> available_backends() {
    std::vector<BackendType> backends;
    backends.push_back(BackendType::CPU);
#if defined(__APPLE__)
    backends.push_back(BackendType::METAL);
#endif
    // Vulkan detection would go here
    backends.push_back(BackendType::VULKAN);
    return backends;
}

Backend* create_backend(BackendType type) {
    switch (type) {
        case BackendType::CPU:
            return create_cpu_backend();
        case BackendType::METAL:
            // return new MetalBackend();  // To be implemented
            return nullptr;
        case BackendType::VULKAN:
            // return new VulkanBackend();  // To be implemented
            return nullptr;
        default:
            return nullptr;
    }
}

void destroy_backend(Backend* backend) {
    if (backend) {
        backend->shutdown();
        delete backend;
    }
}

// InferenceEngine
InferenceEngine::~InferenceEngine() {
    shutdown();
}

bool InferenceEngine::init(const InferenceConfig& config) {
    if (initialized_) return false;

    auto err = initialize();
    if (err != Error::SUCCESS) return false;

    backend_ = std::unique_ptr<Backend>(create_backend(config.backend));
    if (!backend_) return false;

    err = backend_->initialize();
    if (err != Error::SUCCESS) return false;

    model_ = std::make_unique<Model>();
    if (!model_->load_from_gguf(config.model_path, backend_.get())) return false;

    context_ = std::make_unique<Context>();
    if (!context_->init(model_.get(), backend_.get(), config.max_batch, config.max_seq_len)) return false;

    initialized_ = true;
    return true;
}

void InferenceEngine::shutdown() {
    context_.reset();
    model_.reset();
    backend_.reset();
    initialized_ = false;
}

std::vector<int> InferenceEngine::generate(const std::vector<int>& prompt, const GenerationConfig& config) {
    if (!initialized_) return {};
    return context_->generate(prompt, config);
}

bool InferenceEngine::generate_stream(const std::vector<int>& prompt, const GenerationConfig& config,
                                      TokenCallback callback, void* user_data) {
    if (!initialized_) return false;
    return context_->generate_stream(prompt, config, callback, user_data);
}

std::vector<int> InferenceEngine::tokenize(const std::string& text, bool add_bos) const {
    if (!initialized_ || !model_) return {};
    return model_->tokenize(text, add_bos);
}

std::string InferenceEngine::detokenize(const std::vector<int>& tokens) const {
    if (!initialized_ || !model_) return "";
    return model_->detokenize(tokens);
}

} // namespace mtiny

// C API Implementation
extern "C" {

mtiny_error_t mtiny_initialize() {
    return static_cast<mtiny_error_t>(mtiny::initialize());
}

void mtiny_shutdown() {
    mtiny::shutdown();
}

mtiny_backend_t* mtiny_backend_create(mtiny_backend_type_t type) {
    return reinterpret_cast<mtiny_backend_t*>(mtiny::create_backend(static_cast<mtiny::BackendType>(type)));
}

void mtiny_backend_destroy(mtiny_backend_t* backend) {
    mtiny::destroy_backend(reinterpret_cast<mtiny::Backend*>(backend));
}

mtiny_model_t* mtiny_model_load_gguf(const char* path, mtiny_backend_t* backend) {
    if (!path || !backend) return nullptr;
    mtiny::Model* model = new mtiny::Model();
    if (!model->load_from_gguf(path, reinterpret_cast<mtiny::Backend*>(backend))) {
        delete model;
        return nullptr;
    }
    return reinterpret_cast<mtiny_model_t*>(model);
}

void mtiny_model_destroy(mtiny_model_t* model) {
    delete reinterpret_cast<mtiny::Model*>(model);
}

mtiny_context_t* mtiny_context_create(mtiny_model_t* model, mtiny_backend_t* backend, int max_seq_len) {
    if (!model || !backend) return nullptr;
    mtiny::Context* ctx = new mtiny::Context();
    if (!ctx->init(reinterpret_cast<mtiny::Model*>(model), reinterpret_cast<mtiny::Backend*>(backend), 1, max_seq_len)) {
        delete ctx;
        return nullptr;
    }
    return reinterpret_cast<mtiny_context_t*>(ctx);
}

void mtiny_context_destroy(mtiny_context_t* ctx) {
    delete reinterpret_cast<mtiny::Context*>(ctx);
}

int mtiny_generate(mtiny_context_t* ctx, const int* prompt, int prompt_len, int* output, int max_tokens, float temp, float top_p, int top_k) {
    if (!ctx || !prompt || !output) return -1;
    mtiny::GenerationConfig config;
    config.temperature = temp;
    config.top_p = top_p;
    config.top_k = top_k;
    config.max_tokens = max_tokens;
    std::vector<int> prompt_vec(prompt, prompt + prompt_len);
    auto result = reinterpret_cast<mtiny::Context*>(ctx)->generate(prompt_vec, config);
    int n = std::min(max_tokens, (int)result.size());
    std::copy(result.begin(), result.begin() + n, output);
    return n;
}

int mtiny_tokenize(mtiny_model_t* model, const char* text, int* tokens, int max_tokens, int add_bos) {
    if (!model || !text || !tokens) return -1;
    auto result = reinterpret_cast<mtiny::Model*>(model)->tokenize(text, add_bos);
    int n = std::min(max_tokens, (int)result.size());
    std::copy(result.begin(), result.begin() + n, tokens);
    return n;
}

int mtiny_detokenize(mtiny_model_t* model, const int* tokens, int num_tokens, char* buffer, int buffer_size) {
    if (!model || !tokens || !buffer) return -1;
    std::vector<int> tok_vec(tokens, tokens + num_tokens);
    std::string result = reinterpret_cast<mtiny::Model*>(model)->detokenize(tok_vec);
    int n = std::min(buffer_size - 1, (int)result.size());
    std::copy(result.begin(), result.begin() + n, buffer);
    buffer[n] = '\0';
    return n;
}

} // extern "C"