#pragma once

#include "mtiny/types.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace mtiny {

class Backend;

struct BufferDesc {
    size_t size = 0;
    MemoryType memory_type = MemoryType::DEVICE;
    bool host_visible = false;
    bool host_coherent = false;
    bool mappable = false;
    const char* name = nullptr;  // For debugging
};

class Buffer {
public:
    Buffer() = default;
    Buffer(Backend* backend, const BufferDesc& desc);
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    virtual ~Buffer();

    Backend* backend() const { return backend_; }
    size_t size() const { return desc_.size; }
    const BufferDesc& desc() const { return desc_; }
    bool is_mappable() const { return desc_.mappable; }

    // Map for CPU access
    virtual void* map(size_t offset = 0, size_t size = SIZE_MAX);
    virtual void unmap();
    bool is_mapped() const { return mapped_ptr_ != nullptr; }
    void* mapped_ptr() const { return mapped_ptr_; }

    // Copy operations
    virtual void copy_from(Buffer* src, size_t src_offset, size_t dst_offset, size_t size);
    virtual void copy_from_host(const void* src, size_t offset, size_t size);
    virtual void copy_to_host(void* dst, size_t offset, size_t size) const;

    // Debug
    const char* name() const { return desc_.name; }

protected:
    Backend* backend_ = nullptr;
    BufferDesc desc_;
    void* handle_ = nullptr;      // Backend-specific (VkBuffer, MTLBuffer, etc.)
    void* mapped_ptr_ = nullptr;
    size_t mapped_offset_ = 0;
    size_t mapped_size_ = 0;
    bool owns_handle_ = true;

    friend class Backend;
};

// Buffer pool for allocation reuse
class BufferPool {
public:
    BufferPool(Backend* backend);
    ~BufferPool();

    Buffer* acquire(size_t size, MemoryType mem_type = MemoryType::DEVICE);
    void release(Buffer* buffer);
    void clear();

private:
    Backend* backend_;
    struct PoolEntry {
        Buffer* buffer = nullptr;
        size_t size = 0;
        bool in_use = false;
    };
    std::vector<PoolEntry> pools_[3];  // Per MemoryType
};

} // namespace mtiny