#include "mtiny/api.h"
#include <iostream>
#include <vector>
#include <string>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.gguf> [prompt]\n";
        return 1;
    }

    std::string model_path = argv[1];
    std::string prompt = (argc >= 3) ? argv[2] : "Hello, MTiny-LLM!";

    // Initialize
    if (mtiny_initialize() != MTINY_SUCCESS) {
        std::cerr << "Failed to initialize MTiny-LLM\n";
        return 1;
    }

    // Create backend
    mtiny_backend_t* backend = mtiny_backend_create(MTINY_BACKEND_CPU);
    if (!backend) {
        std::cerr << "Failed to create CPU backend\n";
        mtiny_shutdown();
        return 1;
    }

    // Initialize backend (creates Vulkan device for compute shaders)
    if (mtiny_backend_initialize(backend) != MTINY_SUCCESS) {
        std::cerr << "Failed to initialize backend\n";
        mtiny_backend_destroy(backend);
        mtiny_shutdown();
        return 1;
    }

    // Load model
    mtiny_model_t* model = mtiny_model_load_gguf(model_path.c_str(), backend);
    if (!model) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        mtiny_backend_destroy(backend);
        mtiny_shutdown();
        return 1;
    }

    // Create context
    mtiny_context_t* ctx = mtiny_context_create(model, backend, 4096);
    if (!ctx) {
        std::cerr << "Failed to create context\n";
        mtiny_model_destroy(model);
        mtiny_backend_destroy(backend);
        mtiny_shutdown();
        return 1;
    }

    // Check if model has chat template and apply it
    std::string formatted_prompt = prompt;
    const char* chat_template = mtiny_model_get_chat_template(model);
    if (chat_template && chat_template[0] != '\0') {
        // Apply chat template with user message
        const char* roles[1] = {"user"};
        const char* contents[1] = {prompt.c_str()};
        char formatted_buffer[4096];
        int n_formatted = mtiny_model_apply_chat_template(model, roles, contents, 1, 1, formatted_buffer, sizeof(formatted_buffer));
        if (n_formatted > 0) {
            formatted_prompt = std::string(formatted_buffer, n_formatted);
            std::cout << "Applied chat template\n";
        }
    }

    // Tokenize prompt
    std::vector<int> tokens(1024);
    int n_tokens = mtiny_tokenize(model, formatted_prompt.c_str(), tokens.data(), tokens.size(), 1);
    if (n_tokens <= 0) {
        std::cerr << "Failed to tokenize prompt\n";
        mtiny_context_destroy(ctx);
        mtiny_model_destroy(model);
        mtiny_backend_destroy(backend);
        mtiny_shutdown();
        return 1;
    }
    tokens.resize(n_tokens);

    std::cout << "Prompt tokens: " << n_tokens << "\n";
    std::cout << "Generating...\n\n";

    // Generate with lower temperature for more coherent output
    std::vector<int> output(512);
    int n_generated = mtiny_generate(ctx, tokens.data(), tokens.size(), output.data(), 512, 0.3f, 0.9f, 40);

    // Detokenize and print
    char buffer[4096];
    int n_chars = mtiny_detokenize(model, output.data(), n_generated, buffer, sizeof(buffer));
    if (n_chars > 0) {
        std::cout.write(buffer, n_chars);
        std::cout << "\n";
    } else {
        std::cerr << "No output generated (n_generated=" << n_generated << ")\n";
    }

    // Cleanup
    mtiny_context_destroy(ctx);
    mtiny_model_destroy(model);
    mtiny_backend_destroy(backend);
    mtiny_shutdown();

    return 0;
}