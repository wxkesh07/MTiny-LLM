#pragma once

#include <cstdint>
#include <cstddef>

namespace mtiny {

// Data types matching GGML
enum class DataType : uint8_t {
    UNKNOWN = 0,
    F32     = 1,
    F16     = 2,
    BF16    = 3,
    Q4_0    = 4,
    Q4_1    = 5,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    I8      = 10,
    I16     = 11,
    I32     = 12,
    I64     = 13,
    F64     = 14,
    Q4_K    = 15,
    Q5_K    = 16,
    Q6_K    = 17,
    Q3_K    = 18,
    Q2_K    = 19,
};

// Memory location
enum class MemoryType : uint8_t {
    HOST    = 0,  // CPU accessible
    DEVICE  = 1,  // GPU only
    UNIFIED = 2,  // Shared CPU/GPU (Apple Silicon)
};

// Tensor shape (up to 4D for now)
struct Shape {
    int64_t dims[4] = {1, 1, 1, 1};
    int ndim = 1;

    Shape() = default;
    Shape(int64_t d0) : dims{d0, 1, 1, 1}, ndim(1) {}
    Shape(int64_t d0, int64_t d1) : dims{d0, d1, 1, 1}, ndim(2) {}
    Shape(int64_t d0, int64_t d1, int64_t d2) : dims{d0, d1, d2, 1}, ndim(3) {}
    Shape(int64_t d0, int64_t d1, int64_t d2, int64_t d3) : dims{d0, d1, d2, d3}, ndim(4) {}

    int64_t operator[](int i) const { return dims[i]; }
    int64_t& operator[](int i) { return dims[i]; }

    int64_t numel() const {
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= dims[i];
        return n;
    }

    size_t bytes(DataType dt) const;
};

// Device/backend properties
struct DeviceProperties {
    char name[256] = {};
    MemoryType memory_type = MemoryType::HOST;
    size_t max_memory = 0;
    bool supports_fp16 = false;
    bool supports_bf16 = false;
    bool supports_int4 = false;
    bool supports_int8 = false;
    int compute_units = 0;
    int max_workgroup_size = 256;
};

struct MemoryProperties {
    size_t total_memory = 0;
    size_t available_memory = 0;
    bool unified_memory = false;
};

// Backend types
enum class BackendType : uint8_t {
    CPU     = 0,  // Vulkan compute on CPU (lavapipe) or native
    METAL   = 1,  // Apple Metal
    VULKAN  = 2,  // Vulkan (discrete GPU)
};

// Error codes
enum class Error : int32_t {
    SUCCESS = 0,
    INVALID_ARGUMENT = -1,
    OUT_OF_MEMORY = -2,
    NOT_SUPPORTED = -3,
    NOT_INITIALIZED = -4,
    DEVICE_LOST = -5,
    SHADER_COMPILATION_FAILED = -6,
    MODEL_LOAD_FAILED = -7,
    INVALID_MODEL = -8,
};

} // namespace mtiny