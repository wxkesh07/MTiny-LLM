#include "mtiny/tensor.h"
#include "mtiny/buffer.h"
#include "mtiny/backend.h"
#include <cstring>
#include <algorithm>

namespace mtiny {

// Shape::bytes
size_t Shape::bytes(DataType dt) const {
    static const float type_sizes[] = {
        0.0f,       // UNKNOWN (0)
        4.0f,       // F32 (1)
        2.0f,       // F16 (2)
        2.0f,       // BF16 (3)
        0.5625f,    // Q4_0 (4) - 18 bytes per 32 elements = 0.5625
        0.625f,     // Q4_1 (5) - 20 bytes per 32 elements = 0.625
        0.6875f,    // Q5_0 (6) - 22 bytes per 32 elements = 0.6875
        0.75f,      // Q5_1 (7) - 24 bytes per 32 elements = 0.75
        1.0625f,    // Q8_0 (8) - 34 bytes per 32 elements = 1.0625
        1.125f,     // Q8_1 (9) - 36 bytes per 32 elements = 1.125
        1.0f,       // I8 (10)
        2.0f,       // I16 (11)
        4.0f,       // I32 (12)
        8.0f,       // I64 (13)
        8.0f,       // F64 (14)
        0.5625f,    // Q4_K (15) - 144 bytes per 256 elements = 0.5625
        0.6875f,    // Q5_K (16) - 176 bytes per 256 elements = 0.6875
        0.8203125f, // Q6_K (17) - 210 bytes per 256 elements = 0.8203125
        0.4296875f, // Q3_K (18) - 110 bytes per 256 elements = 0.4296875
        0.328125f,  // Q2_K (19) - 84 bytes per 256 elements = 0.328125
    };
    int dt_int = static_cast<int>(dt);
    size_t elem_size = (dt_int >= 0 && dt_int < (int)(sizeof(type_sizes)/sizeof(type_sizes[0]))) ?
                       static_cast<size_t>(type_sizes[dt_int] * numel() + 0.5f) : 0;
    return elem_size;
}

// Tensor constructor
Tensor::Tensor(Backend* backend, const Shape& shape, DataType dtype, MemoryType mem_type)
    : backend_(backend), shape_(shape), dtype_(dtype), mem_type_(mem_type) {
    if (backend_) {
        BufferDesc desc;
        desc.size = shape.bytes(dtype);
        desc.memory_type = mem_type;
        desc.mappable = (mem_type == MemoryType::HOST || mem_type == MemoryType::UNIFIED);
        desc.host_visible = desc.mappable;
        buffer_ = backend_->create_buffer(desc);
        owns_buffer_ = true;
    }
}

Tensor::Tensor(Tensor&& other) noexcept
    : backend_(other.backend_), buffer_(other.buffer_),
      shape_(other.shape_), dtype_(other.dtype_), mem_type_(other.mem_type_),
      offset_(other.offset_), owns_buffer_(other.owns_buffer_),
      host_owner_(std::move(other.host_owner_)) {
    other.backend_ = nullptr;
    other.buffer_ = nullptr;
    other.owns_buffer_ = false;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (owns_buffer_ && buffer_ && backend_) {
            backend_->destroy_buffer(buffer_);
        }
        backend_ = other.backend_;
        buffer_ = other.buffer_;
        shape_ = other.shape_;
        dtype_ = other.dtype_;
        mem_type_ = other.mem_type_;
        offset_ = other.offset_;
        owns_buffer_ = other.owns_buffer_;
        host_owner_ = std::move(other.host_owner_);
        other.backend_ = nullptr;
        other.buffer_ = nullptr;
        other.owns_buffer_ = false;
    }
    return *this;
}

Tensor::~Tensor() {
    if (owns_buffer_ && buffer_ && backend_) {
        backend_->destroy_buffer(buffer_);
    }
}

// View operations
Tensor Tensor::view(const Shape& new_shape) const {
    Tensor view;
    view.backend_ = backend_;
    view.buffer_ = buffer_;
    view.shape_ = new_shape;
    view.dtype_ = dtype_;
    view.mem_type_ = mem_type_;
    view.offset_ = offset_;
    view.host_owner_ = host_owner_;
    view.owns_buffer_ = false;  // View doesn't own buffer
    return view;
}

Tensor Tensor::slice(int dim, int64_t start, int64_t end) const {
    printf("[MTiny] Tensor::slice: this dtype_=%d, dim=%d, start=%lld, end=%lld, shape[dim]=%lld\n", (int)dtype_, dim, (long long)start, (long long)end, (long long)shape_[dim]);
    fflush(stdout);
    if (dim < 0 || dim >= shape_.ndim) {
        printf("[MTiny] Tensor::slice: invalid dim, returning default\n");
        fflush(stdout);
        return Tensor();
    }
    if (start < 0) start += shape_[dim];
    if (end < 0) end += shape_[dim];
    start = std::max<int64_t>(0, start);
    end = std::min<int64_t>(shape_[dim], end);
    if (start >= end) {
        printf("[MTiny] Tensor::slice: start>=end, returning default\n");
        fflush(stdout);
        return Tensor();
    }

    Tensor result;
    result.backend_ = backend_;
    result.buffer_ = buffer_;
    result.shape_ = shape_;
    result.shape_[dim] = end - start;
    result.dtype_ = dtype_;
    result.mem_type_ = mem_type_;
    result.host_owner_ = host_owner_;
    result.owns_buffer_ = false;
    printf("[MTiny] Tensor::slice: result dtype_=%d\n", (int)result.dtype_);
    fflush(stdout);

    // Compute offset for the slice
    // For row-major layout, calculate the linear offset
    size_t element_size = 0;
    switch (dtype_) {
        case DataType::F32: element_size = 4; break;
        case DataType::F16: element_size = 2; break;
        case DataType::BF16: element_size = 2; break;
        case DataType::I8: element_size = 1; break;
        case DataType::I16: element_size = 2; break;
        case DataType::I32: element_size = 4; break;
        case DataType::I64: element_size = 8; break;
        case DataType::F64: element_size = 8; break;
        default: element_size = 4; break;
    }

    // Compute strides (row-major)
    std::vector<int64_t> strides(shape_.ndim);
    strides[shape_.ndim - 1] = 1;
    for (int i = shape_.ndim - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape_[i + 1];
    }

    // Calculate offset in elements
    int64_t element_offset = 0;
    for (int i = 0; i < shape_.ndim; ++i) {
        int64_t idx = (i == dim) ? start : 0;
        element_offset += idx * strides[i];
    }

    result.offset_ = offset_ + static_cast<size_t>(element_offset) * element_size;
    return result;
}

Tensor Tensor::transpose(int dim0, int dim1) const {
    if (dim0 < 0 || dim0 >= shape_.ndim || dim1 < 0 || dim1 >= shape_.ndim) return Tensor();
    Tensor result;
    result.backend_ = backend_;
    result.buffer_ = buffer_;
    result.shape_ = shape_;
    std::swap(result.shape_[dim0], result.shape_[dim1]);
    result.dtype_ = dtype_;
    result.mem_type_ = mem_type_;
    result.offset_ = offset_;
    result.host_owner_ = host_owner_;
    result.owns_buffer_ = false;
    // Strides would need update
    return result;
}

Tensor Tensor::reshape(const Shape& new_shape) const {
    if (new_shape.numel() != numel()) return Tensor();
    Tensor result;
    result.backend_ = backend_;
    result.buffer_ = buffer_;
    result.shape_ = new_shape;
    result.dtype_ = dtype_;
    result.mem_type_ = mem_type_;
    result.offset_ = offset_;
    result.host_owner_ = host_owner_;
    result.owns_buffer_ = false;
    return result;
}

// Data mapping
void* Tensor::map() {
    if (host_owner_) {
        return host_owner_->data() + offset_;
    }
    printf("[MTiny] Tensor::map: this=%p, buffer_=%p, backend_=%p, offset_=%zu, dtype=%d\n",
           this, buffer_, backend_, offset_, (int)dtype_);
    fflush(stdout);
    if (!buffer_ || !backend_) {
        printf("[MTiny] Tensor::map: returning nullptr (buffer_=%p, backend_=%p)\n", buffer_, backend_);
        fflush(stdout);
        return nullptr;
    }
    void* result = buffer_->map(offset_, shape_.bytes(dtype_));
    printf("[MTiny] Tensor::map: result=%p\n", result);
    fflush(stdout);
    return result;
}

const void* Tensor::map() const {
    if (host_owner_) {
        return host_owner_->data() + offset_;
    }
    printf("[MTiny] Tensor::map const: this=%p, buffer_=%p, backend_=%p, offset_=%zu, dtype=%d\n",
           this, buffer_, backend_, offset_, (int)dtype_);
    fflush(stdout);
    if (!buffer_ || !backend_) {
        printf("[MTiny] Tensor::map const: returning nullptr (buffer_=%p, backend_=%p)\n", buffer_, backend_);
        fflush(stdout);
        return nullptr;
    }
    void* result = buffer_->map(offset_, shape_.bytes(dtype_));
    printf("[MTiny] Tensor::map const: result=%p\n", result);
    fflush(stdout);
    return result;
}

void Tensor::unmap() const {
    if (host_owner_) return;
    if (buffer_) buffer_->unmap();
}

// Copy operations
void Tensor::copy_from(const Tensor& src) {
    if (host_owner_) {
        if (!src.host_owner_) return;
        size_t n = std::min(bytes(), src.bytes());
        std::memcpy(host_owner_->data() + offset_,
                    src.host_owner_->data() + src.offset_, n);
        return;
    }
    if (!backend_ || !src.backend_) return;
    if (bytes() != src.bytes()) return;

    if (backend_ == src.backend_) {
        backend_->copy_buffer(buffer_, src.buffer_, bytes(), offset_, src.offset_);
    } else {
        // Cross-backend copy: stage through host
        std::vector<uint8_t> staging(bytes());
        src.copy_to_host(staging.data(), bytes());
        copy_from_host(staging.data(), bytes());
    }
}

void Tensor::copy_from_host(const void* src, size_t bytes) {
    if (host_owner_) {
        size_t n = std::min(bytes, host_owner_->size() - offset_);
        std::memcpy(host_owner_->data() + offset_, src, n);
        return;
    }
    if (!buffer_ || !backend_) return;
    backend_->copy_host_to_buffer(buffer_, src, bytes, offset_);
}

void Tensor::copy_to_host(void* dst, size_t bytes) const {
    if (host_owner_) {
        size_t n = std::min(bytes, host_owner_->size() - offset_);
        std::memcpy(dst, host_owner_->data() + offset_, n);
        return;
    }
    if (!buffer_ || !backend_) return;
    backend_->copy_buffer_to_host(dst, buffer_, bytes, offset_);
}

// Factory methods
Tensor Tensor::zeros(Backend* backend, const Shape& shape, DataType dtype) {
    Tensor t(backend, shape, dtype);
    if (t.buffer_) {
        std::vector<uint8_t> zeros(t.bytes(), 0);
        t.copy_from_host(zeros.data(), zeros.size());
    }
    return t;
}

Tensor Tensor::ones(Backend* backend, const Shape& shape, DataType dtype) {
    Tensor t(backend, shape, dtype);
    if (t.buffer_) {
        // Fill with 1s (type-dependent)
        if (dtype == DataType::F32) {
            std::vector<float> ones(t.numel(), 1.0f);
            t.copy_from_host(ones.data(), ones.size() * sizeof(float));
        } else if (dtype == DataType::F16) {
            // F16 ones
            std::vector<uint16_t> ones(t.numel(), 0x3C00);  // FP16 1.0
            t.copy_from_host(ones.data(), ones.size() * sizeof(uint16_t));
        }
    }
    return t;
}

Tensor Tensor::from_host(Backend* backend, const void* data, const Shape& shape, DataType dtype) {
    Tensor t(backend, shape, dtype);
    if (t.buffer_) {
        t.copy_from_host(data, t.bytes());
    }
    return t;
}

Tensor Tensor::from_buffer(Backend* backend, Buffer* buffer, const Shape& shape, DataType dtype, size_t offset) {
    Tensor t;
    t.backend_ = backend;
    t.buffer_ = buffer;
    t.shape_ = shape;
    t.dtype_ = dtype;
    t.offset_ = offset;
    t.owns_buffer_ = false;
    return t;
}

Tensor Tensor::from_host_owned(const void* data, size_t nbytes, const Shape& shape, DataType dtype) {
    Tensor t;
    t.shape_ = shape;
    t.dtype_ = dtype;
    t.mem_type_ = MemoryType::HOST;
    t.host_owner_ = std::make_shared<std::vector<uint8_t>>(nbytes);
    if (data && nbytes > 0) {
        std::memcpy(t.host_owner_->data(), data, nbytes);
    }
    return t;
}

// Quantization (stubs - backend implements)
Tensor Tensor::quantize_q4_0(Backend* backend, const Tensor& src) {
    return backend->quantize_q4_0(src);
}

Tensor Tensor::quantize_q4_k(Backend* backend, const Tensor& src) {
    return backend->quantize_q4_k(src);
}

Tensor Tensor::quantize_q8_0(Backend* backend, const Tensor& src) {
    return backend->quantize_q8_0(src);
}

Tensor Tensor::dequantize(Backend* backend) const {
    return backend->dequantize(*this);
}

} // namespace mtiny