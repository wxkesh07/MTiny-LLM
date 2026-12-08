#pragma once

#include "mtiny/types.h"
#include <memory>
#include <string>
#include <vector>

namespace mtiny {

class Backend;
class Buffer;

struct TensorView {
    void* data = nullptr;
    Shape shape;
    DataType dtype = DataType::UNKNOWN;
    int64_t stride[4] = {0, 0, 0, 0};  // Row-major strides
    int offset = 0;
};

class Tensor {
public:
    Tensor() = default;
    Tensor(Backend* backend, const Shape& shape, DataType dtype, MemoryType mem_type = MemoryType::DEVICE);
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    // Properties
    Backend* backend() const { return backend_; }
    const Shape& shape() const { return shape_; }
    DataType dtype() const { return dtype_; }
    // Debug: direct access to dtype_ member
    DataType dtype_raw() const { return dtype_; }
    MemoryType memory_type() const { return mem_type_; }
    size_t bytes() const { return shape_.bytes(dtype_); }
    int64_t numel() const { return shape_.numel(); }
    bool empty() const { return numel() == 0; }

    // Access underlying buffer (for descriptor binding)
    Buffer* buffer() { return buffer_; }
    const Buffer* buffer() const { return buffer_; }

    // Buffer offset (for sub-tensor views)
    size_t offset() const { return offset_; }

    // View operations (no copy, share underlying buffer)
    Tensor view(const Shape& new_shape) const;
    Tensor slice(int dim, int64_t start, int64_t end) const;
    Tensor transpose(int dim0, int dim1) const;
    Tensor reshape(const Shape& new_shape) const;  // Contiguous reshape

    // Data access (may synchronize)
    void* data() { return map(); }
    const void* data() const { return map(); }
    void* map();      // Map for CPU access (blocks if needed)
    const void* map() const;  // Const version
    void unmap() const;     // Unmap after CPU access (const since it doesn't modify tensor state)

    // Copy operations
    void copy_from(const Tensor& src);  // Backend handles cross-device
    void copy_from_host(const void* src, size_t bytes);
    void copy_to_host(void* dst, size_t bytes) const;

    // Quantization helpers
    static Tensor quantize_q4_0(Backend* backend, const Tensor& src);
    static Tensor quantize_q4_k(Backend* backend, const Tensor& src);
    static Tensor quantize_q8_0(Backend* backend, const Tensor& src);
    Tensor dequantize(Backend* backend) const;

    // Factory methods
    static Tensor zeros(Backend* backend, const Shape& shape, DataType dtype = DataType::F32);
    static Tensor ones(Backend* backend, const Shape& shape, DataType dtype = DataType::F32);
    static Tensor from_host(Backend* backend, const void* data, const Shape& shape, DataType dtype);
    static Tensor from_buffer(Backend* backend, Buffer* buffer, const Shape& shape, DataType dtype, size_t offset = 0);

    // Backend-free tensor: owns a host allocation. Used by the reference
    // inference path, which needs weights without a GPU backend.
    static Tensor from_host_owned(const void* data, size_t nbytes, const Shape& shape, DataType dtype);

private:
    Backend* backend_ = nullptr;
    Buffer* buffer_ = nullptr;
    Shape shape_;
    DataType dtype_ = DataType::UNKNOWN;
    MemoryType mem_type_ = MemoryType::DEVICE;
    size_t offset_ = 0;
    bool owns_buffer_ = false;
    std::shared_ptr<std::vector<uint8_t>> host_owner_;

    friend class Backend;
    friend class Buffer;
};

// Tensor operations (executed via Backend)
namespace ops {

// Binary ops
void add(Tensor& out, const Tensor& a, const Tensor& b);
void mul(Tensor& out, const Tensor& a, const Tensor& b);

// Unary ops
void silu(Tensor& out, const Tensor& in);      // SiLU / Swish
void gelu(Tensor& out, const Tensor& in);      // GELU
void relu(Tensor& out, const Tensor& in);
void rms_norm(Tensor& out, const Tensor& in, const Tensor& weight, float eps = 1e-6f);
void rope(Tensor& out, const Tensor& in, int pos, int dim, float theta = 10000.0f);

// Matmul
void matmul(Tensor& out, const Tensor& a, const Tensor& b, bool trans_a = false, bool trans_b = false);
void batched_matmul(Tensor& out, const Tensor& a, const Tensor& b);  // [B, M, K] x [B, K, N]

// Attention
void attention_qkv(Tensor& qkv, const Tensor& x, const Tensor& weight);
void attention_scores(Tensor& scores, const Tensor& q, const Tensor& k, float scale);
void attention_softmax(Tensor& out, const Tensor& scores, const Tensor* mask = nullptr);
void attention_output(Tensor& out, const Tensor& attn, const Tensor& v);

// Reduction
void sum(Tensor& out, const Tensor& in, int dim, bool keepdim = false);
void mean(Tensor& out, const Tensor& in, int dim, bool keepdim = false);

// Copy/transform
void copy(Tensor& dst, const Tensor& src);
void transpose(Tensor& dst, const Tensor& src, int dim0, int dim1);
void contiguous(Tensor& dst, const Tensor& src);

} // namespace ops

} // namespace mtiny