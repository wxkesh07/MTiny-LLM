#include "cpu_backend_impl.h"

namespace mtiny {

void CpuDescriptorSet::write_buffer(uint32_t binding, const Buffer* buffer, size_t offset, size_t size) {
    VkDescriptorBufferInfo buffer_info{};
    // Need to const_cast since we only read from it
    if (auto* cpu_buffer = dynamic_cast<CpuBuffer*>(const_cast<Buffer*>(buffer))) {
        buffer_info.buffer = cpu_buffer->vk_buffer();
        buffer_info.offset = offset;
        buffer_info.range = size == 0 ? cpu_buffer->size() : size;
        buffer_infos_.push_back(buffer_info);
    }
    // Only support CpuBuffer for now
}

void CpuDescriptorSet::write_image(uint32_t binding, void* image_view, void* sampler) {
    // Not implemented for compute-only backend
    (void)binding;
    (void)image_view;
    (void)sampler;
}

} // namespace mtiny