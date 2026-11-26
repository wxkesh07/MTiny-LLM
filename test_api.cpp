// Simple API test - verifies the public API compiles
#include "mtiny/api.h"
#include <iostream>
#include <vector>

int main() {
    // Test version
    auto v = mtiny::version();
    std::cout << "MTiny-LLM version: " << v.major << "." << v.minor << "." << v.patch << "\n";

    // Test initialization
    mtiny::Error err = mtiny::initialize();
    if (err != mtiny::Error::SUCCESS) {
        std::cerr << "Failed to initialize\n";
        return 1;
    }

    // Test available backends
    auto backends = mtiny::available_backends();
    std::cout << "Available backends: " << backends.size() << "\n";

    // Test backend creation
    auto* backend = mtiny::create_backend(mtiny::BackendType::CPU);
    if (!backend) {
        std::cerr << "Failed to create CPU backend\n";
        mtiny::shutdown();
        return 1;
    }

    // Test backend initialization
    err = backend->initialize();
    if (err != mtiny::Error::SUCCESS) {
        std::cerr << "Failed to initialize backend\n";
        mtiny::destroy_backend(backend);
        mtiny::shutdown();
        return 1;
    }

    std::cout << "Backend initialized successfully\n";
    std::cout << "Backend type: " << static_cast<int>(backend->type()) << "\n";

    // Test tensor creation
    mtiny::Shape shape = {1, 10, 512};
    auto tensor = backend->create_tensor(shape, mtiny::DataType::F16);
    std::cout << "Tensor created: " << tensor.numel() << " elements\n";

    // Test buffer creation
    mtiny::BufferDesc desc;
    desc.size = 1024;
    desc.memory_type = mtiny::MemoryType::HOST;
    desc.mappable = true;
    auto* buffer = backend->create_buffer(desc);
    std::cout << "Buffer created: " << buffer->size() << " bytes\n";

    // Cleanup
    backend->destroy_buffer(buffer);
    mtiny::destroy_backend(backend);
    mtiny::shutdown();

    std::cout << "All API tests passed!\n";
    return 0;
}