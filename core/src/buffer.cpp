#include "mtiny/buffer.h"
#include "mtiny/backend.h"
#include <cstring>

namespace mtiny {

Buffer::Buffer(Backend* backend, const BufferDesc& desc)
    : backend_(backend), desc_(desc) {
    // Backend-specific allocation happens in derived classes
}

Buffer::Buffer(Buffer&& other) noexcept
    : backend_(other.backend_), desc_(other.desc_),
      handle_(other.handle_), mapped_ptr_(other.mapped_ptr_),
      mapped_offset_(other.mapped_offset_), mapped_size_(other.mapped_size_),
      owns_handle_(other.owns_handle_) {
    other.handle_ = nullptr;
    other.mapped_ptr_ = nullptr;
    other.owns_handle_ = false;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        if (owns_handle_ && handle_ && backend_) {
            backend_->destroy_buffer(this);
        }
        backend_ = other.backend_;
        desc_ = other.desc_;
        handle_ = other.handle_;
        mapped_ptr_ = other.mapped_ptr_;
        mapped_offset_ = other.mapped_offset_;
        mapped_size_ = other.mapped_size_;
        owns_handle_ = other.owns_handle_;
        other.handle_ = nullptr;
        other.mapped_ptr_ = nullptr;
        other.owns_handle_ = false;
    }
    return *this;
}

Buffer::~Buffer() {
    // Backend owns the buffer lifecycle; don't call destroy_buffer here
    // to avoid double-free / recursion. The backend's destroy_buffer will delete this.
}

void* Buffer::map(size_t offset, size_t size) {
    if (!backend_ || !handle_) return nullptr;
    if (size == SIZE_MAX) size = desc_.size - offset;
    if (offset + size > desc_.size) return nullptr;

    mapped_ptr_ = backend_->map_buffer(this, offset, size);
    if (mapped_ptr_) {
        mapped_offset_ = offset;
        mapped_size_ = size;
    }
    return mapped_ptr_;
}

void Buffer::unmap() {
    if (backend_ && handle_ && mapped_ptr_) {
        backend_->unmap_buffer(this);
        mapped_ptr_ = nullptr;
        mapped_offset_ = 0;
        mapped_size_ = 0;
    }
}

void Buffer::copy_from(Buffer* src, size_t src_offset, size_t dst_offset, size_t size) {
    if (!backend_ || !src || !src->backend_) return;
    if (backend_ == src->backend_) {
        backend_->copy_buffer(this, src, size, dst_offset, src_offset);
    } else {
        // Cross-backend via host
        std::vector<uint8_t> staging(size);
        src->backend_->copy_buffer_to_host(staging.data(), src, size, src_offset);
        backend_->copy_host_to_buffer(this, staging.data(), size, dst_offset);
    }
}

void Buffer::copy_from_host(const void* src, size_t offset, size_t size) {
    if (backend_) backend_->copy_host_to_buffer(this, src, size, offset);
}

void Buffer::copy_to_host(void* dst, size_t offset, size_t size) const {
    if (backend_) backend_->copy_buffer_to_host(dst, this, size, offset);
}

// BufferPool
BufferPool::BufferPool(Backend* backend) : backend_(backend) {}

BufferPool::~BufferPool() {
    clear();
}

Buffer* BufferPool::acquire(size_t size, MemoryType mem_type) {
    int idx = static_cast<int>(mem_type);
    if (idx < 0 || idx >= 3) idx = 0;

    for (auto& entry : pools_[idx]) {
        if (!entry.in_use && entry.size >= size) {
            entry.in_use = true;
            return entry.buffer;
        }
    }

    // Allocate new
    BufferDesc desc;
    desc.size = size;
    desc.memory_type = mem_type;
    desc.mappable = (mem_type == MemoryType::HOST || mem_type == MemoryType::UNIFIED);
    Buffer* buffer = backend_->create_buffer(desc);

    PoolEntry entry;
    entry.buffer = buffer;
    entry.size = size;
    entry.in_use = true;
    pools_[idx].push_back(entry);

    return buffer;
}

void BufferPool::release(Buffer* buffer) {
    for (auto& pool : pools_) {
        for (auto& entry : pool) {
            if (entry.buffer == buffer) {
                entry.in_use = false;
                return;
            }
        }
    }
}

void BufferPool::clear() {
    for (auto& pool : pools_) {
        for (auto& entry : pool) {
            if (entry.buffer) {
                backend_->destroy_buffer(entry.buffer);
                entry.buffer = nullptr;
            }
        }
        pool.clear();
    }
}

} // namespace mtiny