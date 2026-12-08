#pragma once

#include "mtiny/types.h"
#include "mtiny/tensor.h"
#include "mtiny/buffer.h"
#include "mtiny/backend.h"
#include "mtiny/model.h"
#include "mtiny/context.h"

namespace mtiny {

// Version info
struct Version {
    int major = 0;
    int minor = 1;
    int patch = 0;
    const char* commit = nullptr;
};

inline Version version() {
    return {0, 1, 0, "dev"};
}

// Global initialization
Error initialize();
void shutdown();
bool is_initialized();

// Logging
enum class LogLevel : int {
    DEBUG = 0,
    INFO = 1,
    WARN = 2,
    ERROR = 3,
    FATAL = 4,
};

using LogCallback = void(*)(LogLevel level, const char* message, void* user_data);
void set_log_callback(LogCallback callback, void* user_data = nullptr);

// Backend management
std::vector<BackendType> available_backends();
Backend* create_backend(BackendType type);
void destroy_backend(Backend* backend);

// High-level inference API
struct InferenceConfig {
    BackendType backend = BackendType::CPU;
    std::string model_path;
    GenerationConfig generation;
    int max_batch = 1;
    int max_seq_len = 4096;
    bool use_mmap = true;
    bool use_mlock = false;
    int n_gpu_layers = 0;  // 0 = all on backend
};

class InferenceEngine {
public:
    InferenceEngine() = default;
    ~InferenceEngine();

    bool init(const InferenceConfig& config);
    void shutdown();

    std::vector<int> generate(const std::vector<int>& prompt, const GenerationConfig& config = {});
    bool generate_stream(const std::vector<int>& prompt, const GenerationConfig& config,
                         TokenCallback callback, void* user_data = nullptr);

    std::vector<int> tokenize(const std::string& text, bool add_bos = true) const;
    std::string detokenize(const std::vector<int>& tokens) const;

    Model* model() const { return model_.get(); }
    Context* context() const { return context_.get(); }
    Backend* backend() const { return backend_.get(); }

    bool is_initialized() const { return initialized_; }

private:
    std::unique_ptr<Backend> backend_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<Context> context_;
    bool initialized_ = false;
};

} // namespace mtiny

// C API for language bindings
#ifdef __cplusplus
extern "C" {
#endif

typedef struct mtiny_backend_t mtiny_backend_t;
typedef struct mtiny_model_t mtiny_model_t;
typedef struct mtiny_context_t mtiny_context_t;
typedef struct mtiny_tensor_t mtiny_tensor_t;
typedef struct mtiny_buffer_t mtiny_buffer_t;

typedef enum {
    MTINY_SUCCESS = 0,
    MTINY_ERROR_INVALID_ARG = -1,
    MTINY_ERROR_OOM = -2,
    MTINY_ERROR_NOT_SUPPORTED = -3,
    MTINY_ERROR_NOT_INIT = -4,
    MTINY_ERROR_DEVICE_LOST = -5,
    MTINY_ERROR_SHADER = -6,
    MTINY_ERROR_MODEL = -7,
    MTINY_ERROR_INVALID_MODEL = -8,
} mtiny_error_t;

typedef enum {
    MTINY_BACKEND_CPU = 0,
    MTINY_BACKEND_METAL = 1,
    MTINY_BACKEND_VULKAN = 2,
} mtiny_backend_type_t;

typedef enum {
    MTINY_DTYPE_F32 = 1,
    MTINY_DTYPE_F16 = 2,
    MTINY_DTYPE_Q4_0 = 4,
    MTINY_DTYPE_Q4_K = 15,
    MTINY_DTYPE_Q8_0 = 8,
} mtiny_dtype_t;

mtiny_error_t mtiny_initialize();
void mtiny_shutdown();

mtiny_backend_t* mtiny_backend_create(mtiny_backend_type_t type);
mtiny_error_t mtiny_backend_initialize(mtiny_backend_t* backend);
void mtiny_backend_destroy(mtiny_backend_t* backend);

mtiny_model_t* mtiny_model_load_gguf(const char* path, mtiny_backend_t* backend);
void mtiny_model_destroy(mtiny_model_t* model);

mtiny_context_t* mtiny_context_create(mtiny_model_t* model, mtiny_backend_t* backend, int max_seq_len);
void mtiny_context_destroy(mtiny_context_t* ctx);

int mtiny_generate(mtiny_context_t* ctx, const int* prompt, int prompt_len, int* output, int max_tokens, float temp, float top_p, int top_k);
int mtiny_tokenize(mtiny_model_t* model, const char* text, int* tokens, int max_tokens, int add_bos);
int mtiny_detokenize(mtiny_model_t* model, const int* tokens, int num_tokens, char* buffer, int buffer_size);

// Chat template
const char* mtiny_model_get_chat_template(mtiny_model_t* model);
int mtiny_model_apply_chat_template(mtiny_model_t* model, const char** roles, const char** contents, int num_messages, int add_assistant_prompt, char* buffer, int buffer_size);

#ifdef __cplusplus
}
#endif