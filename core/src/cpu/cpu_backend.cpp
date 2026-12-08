#include "cpu_backend_impl.h"

namespace mtiny {

Error CpuBackend::initialize(const DeviceProperties* preferred) {
    printf("[MTiny] CpuBackend::initialize() called\n");
    fflush(stdout);
    // Create Vulkan instance with lavapipe (CPU Vulkan implementation)
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "MTiny-LLM CPU Backend";
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;

    // Enable required extensions
    std::vector<const char*> extensions = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };

    create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    create_info.ppEnabledExtensionNames = extensions.data();

    VkResult result = vkCreateInstance(&create_info, nullptr, &instance_);
    if (result != VK_SUCCESS) return Error::NOT_SUPPORTED;

    // Find physical device (prefer lavapipe/CPU, but accept any with compute)
    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (device_count == 0) return Error::NOT_SUPPORTED;

    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());

    // First pass: prefer CPU device (lavapipe)
    for (auto dev : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical_device_ = dev;
            break;
        }
    }

    // Second pass: if no CPU device, find any device with compute queue
    if (!physical_device_) {
        for (auto dev : devices) {
            uint32_t queue_family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &queue_family_count, nullptr);
            std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &queue_family_count, queue_families.data());

            for (uint32_t i = 0; i < queue_family_count; ++i) {
                if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    physical_device_ = dev;
                    queue_family_index_ = i;
                    break;
                }
            }
            if (physical_device_) break;
        }
    }

    // Fallback: use first device
    if (!physical_device_) physical_device_ = devices[0];

    // Get queue family (if not already found in device selection)
    if (queue_family_index_ == UINT32_MAX) {
        uint32_t queue_family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &queue_family_count, nullptr);
        std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &queue_family_count, queue_families.data());

        for (uint32_t i = 0; i < queue_family_count; ++i) {
            if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family_index_ = i;
                break;
            }
        }
        if (queue_family_index_ == UINT32_MAX) return Error::NOT_SUPPORTED;
    }

    // Create device
    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family_index_;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &queue_priority;

    VkPhysicalDeviceFeatures features{};
    features.shaderInt64 = VK_TRUE;
    features.shaderInt16 = VK_TRUE;

    VkPhysicalDeviceVulkan11Features features11{};
    features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    features11.storageBuffer16BitAccess = VK_TRUE;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.pEnabledFeatures = &features;
    device_info.pNext = &features11;

    // Print device info for debugging
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical_device_, &props);
    printf("[MTiny] Selected device: %s (type=%d)\n", props.deviceName, props.deviceType);
    fflush(stdout);

    result = vkCreateDevice(physical_device_, &device_info, nullptr, &device_);
    if (result != VK_SUCCESS) {
        printf("[MTiny] vkCreateDevice failed: %d\n", result);
        fflush(stdout);
        return Error::NOT_SUPPORTED;
    }
    printf("[MTiny] Device created successfully\n");
    fflush(stdout);

    vkGetDeviceQueue(device_, queue_family_index_, 0, &queue_);
    printf("[MTiny] Queue acquired\n");

    // Create command pool
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = queue_family_index_;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_);

    // Create descriptor pool
    std::vector<VkDescriptorPoolSize> pool_sizes = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024},
    };
    VkDescriptorPoolCreateInfo dp_info{};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.maxSets = 1024;
    dp_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_info.pPoolSizes = pool_sizes.data();
    vkCreateDescriptorPool(device_, &dp_info, nullptr, &descriptor_pool_);

    // Get memory properties
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &memory_properties_);

    initialized_ = true;
    return Error::SUCCESS;
}

void CpuBackend::shutdown() {
    if (!initialized_) return;
    vkDeviceWaitIdle(device_);

    if (command_pool_) vkDestroyCommandPool(device_, command_pool_, nullptr);
    if (descriptor_pool_) vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
    if (device_) vkDestroyDevice(device_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);

    instance_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    physical_device_ = VK_NULL_HANDLE;
    initialized_ = false;
}

bool CpuBackend::is_initialized() const { return initialized_; }

DeviceProperties CpuBackend::get_properties() const {
    DeviceProperties props{};
    VkPhysicalDeviceProperties vk_props;
    vkGetPhysicalDeviceProperties(physical_device_, &vk_props);
    strncpy(props.name, vk_props.deviceName, sizeof(props.name) - 1);
    props.memory_type = MemoryType::HOST;
    props.max_memory = 0; // System RAM
    props.supports_fp16 = true;
    props.supports_int4 = true;
    props.compute_units = vk_props.limits.maxComputeWorkGroupInvocations;
    props.max_workgroup_size = vk_props.limits.maxComputeWorkGroupInvocations;
    return props;
}

MemoryProperties CpuBackend::get_memory_properties() const {
    MemoryProperties props{};
    props.unified_memory = true;
    return props;
}

Buffer* CpuBackend::create_buffer(const BufferDesc& desc) {
    return new CpuBuffer(this, desc);
}

void CpuBackend::destroy_buffer(Buffer* buffer) {
    printf("[MTiny] CpuBackend::destroy_buffer: buffer=%p\n", buffer);
    fflush(stdout);
    delete buffer;
    printf("[MTiny] CpuBackend::destroy_buffer: done\n");
    fflush(stdout);
}

BufferPool* CpuBackend::create_pool() {
    return new BufferPool(this);
}

Tensor CpuBackend::create_tensor(const Shape& shape, DataType dtype, MemoryType mem_type) {
    printf("[MTiny] CpuBackend::create_tensor: shape ndim=%d, dtype=%d\n", (int)shape.ndim, (int)dtype);
    fflush(stdout);
    return Tensor(this, shape, dtype, mem_type);
}

ShaderModule* CpuBackend::create_shader_module(const ShaderModuleDesc& desc) {
    auto* module = new CpuShaderModule();
    module->set_backend(this);

    // Create Vulkan shader module from SPIR-V
    const uint32_t* spirv_code = static_cast<const uint32_t*>(desc.code);
    size_t code_size = desc.code_size;
    VkShaderModule shader_module = create_shader_module_impl(device_, spirv_code, code_size);

    if (shader_module == VK_NULL_HANDLE) {
        delete module;
        return nullptr;
    }

    static_cast<CpuShaderModule*>(module)->set_shader_module(shader_module);
    return module;
}

void CpuBackend::destroy_shader_module(ShaderModule* module) {
    if (auto* cpu_module = dynamic_cast<CpuShaderModule*>(module)) {
        if (cpu_module->shader_module() != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device_, cpu_module->shader_module(), nullptr);
        }
    }
    delete module;
}

Pipeline* CpuBackend::create_pipeline(const PipelineDesc& desc) {
    auto* pipeline = new CpuPipeline();
    pipeline->set_backend(this);

    // Get the shader module
    CpuShaderModule* shader_module = dynamic_cast<CpuShaderModule*>(desc.shader);
    if (!shader_module || shader_module->shader_module() == VK_NULL_HANDLE) {
        delete pipeline;
        return nullptr;
    }

    // Create descriptor set layout from layout description
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (const auto& binding : desc.layout.bindings) {
        VkDescriptorSetLayoutBinding layout_binding{};
        layout_binding.binding = binding.binding;
        layout_binding.descriptorType = static_cast<VkDescriptorType>(binding.type);
        layout_binding.descriptorCount = binding.count;
        layout_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(layout_binding);
    }

    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = static_cast<uint32_t>(bindings.size());
    layout_info.pBindings = bindings.data();

    VkDescriptorSetLayout descriptor_set_layout;
    VkResult result = vkCreateDescriptorSetLayout(device_, &layout_info, nullptr, &descriptor_set_layout);
    if (result != VK_SUCCESS) {
        delete pipeline;
        return nullptr;
    }

    // Create pipeline layout
    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &descriptor_set_layout;

    VkPipelineLayout pipeline_layout;
    result = vkCreatePipelineLayout(device_, &pipeline_layout_info, nullptr, &pipeline_layout);
    if (result != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(device_, descriptor_set_layout, nullptr);
        delete pipeline;
        return nullptr;
    }

    // Create compute pipeline
    VkPipelineShaderStageCreateInfo shader_stage{};
    shader_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shader_stage.module = shader_module->shader_module();
    shader_stage.pName = "main";

    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = shader_stage;
    pipeline_info.layout = pipeline_layout;

    VkPipeline vk_pipeline;
    result = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &vk_pipeline);
    if (result != VK_SUCCESS) {
        vkDestroyPipelineLayout(device_, pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, descriptor_set_layout, nullptr);
        delete pipeline;
        return nullptr;
    }

    // Store in CpuPipeline
    static_cast<CpuPipeline*>(pipeline)->set_pipeline(vk_pipeline);
    static_cast<CpuPipeline*>(pipeline)->set_pipeline_layout(pipeline_layout);
    static_cast<CpuPipeline*>(pipeline)->set_descriptor_set_layout(descriptor_set_layout);

    return pipeline;
}

void CpuBackend::destroy_pipeline(Pipeline* pipeline) {
    if (auto* cpu_pipeline = dynamic_cast<CpuPipeline*>(pipeline)) {
        if (cpu_pipeline->pipeline() != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, cpu_pipeline->pipeline(), nullptr);
        }
        if (cpu_pipeline->pipeline_layout() != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, cpu_pipeline->pipeline_layout(), nullptr);
        }
        if (cpu_pipeline->descriptor_set_layout() != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device_, cpu_pipeline->descriptor_set_layout(), nullptr);
        }
    }
    delete pipeline;
}

DescriptorSet* CpuBackend::create_descriptor_set(const DescriptorSetLayoutDesc& layout) {
    auto* set = new CpuDescriptorSet();

    // We need a layout to allocate from - this will be set when used with a pipeline
    // For now, just create the object. The actual allocation happens in dispatch.

    return set;
}

void CpuBackend::destroy_descriptor_set(DescriptorSet* set) {
    printf("[MTiny] CpuBackend::destroy_descriptor_set: entry, set=%p\n", set);
    fflush(stdout);
    if (auto* cpu_set = dynamic_cast<CpuDescriptorSet*>(set)) {
        printf("[MTiny] CpuBackend::destroy_descriptor_set: cpu_set=%p, desc_set=%p, device=%p, pool=%p\n",
               cpu_set, (void*)cpu_set->descriptor_set(), (void*)device_, (void*)descriptor_pool_);
        fflush(stdout);
        if (cpu_set->descriptor_set() != VK_NULL_HANDLE) {
            VkDescriptorSet desc_set = cpu_set->descriptor_set();
            printf("[MTiny] CpuBackend::destroy_descriptor_set: calling vkFreeDescriptorSets\n");
            fflush(stdout);
            vkFreeDescriptorSets(device_, descriptor_pool_, 1, &desc_set);
            printf("[MTiny] CpuBackend::destroy_descriptor_set: vkFreeDescriptorSets done\n");
            fflush(stdout);
        }
    }
    printf("[MTiny] CpuBackend::destroy_descriptor_set: deleting set object\n");
    fflush(stdout);
    delete set;
    printf("[MTiny] CpuBackend::destroy_descriptor_set: done\n");
    fflush(stdout);
}

ComputeGraph* CpuBackend::create_compute_graph() {
    return new CpuComputeGraph();
}

void CpuBackend::destroy_compute_graph(ComputeGraph* graph) {
    delete graph;
}

Error CpuBackend::dispatch(Pipeline* pipeline, DescriptorSet* descriptors,
                           const uint32_t workgroups[3]) {
    auto* cpu_pipeline = dynamic_cast<CpuPipeline*>(pipeline);
    auto* cpu_set = dynamic_cast<CpuDescriptorSet*>(descriptors);

    if (!cpu_pipeline || !cpu_set) {
        return Error::INVALID_ARGUMENT;
    }

    // Allocate descriptor set if not already allocated
    if (cpu_set->descriptor_set() == VK_NULL_HANDLE) {
        VkDescriptorSetLayout layout = cpu_pipeline->descriptor_set_layout();
        VkDescriptorSetAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc_info.descriptorPool = descriptor_pool_;
        alloc_info.descriptorSetCount = 1;
        alloc_info.pSetLayouts = &layout;

        VkDescriptorSet descriptor_set;
        VkResult result = vkAllocateDescriptorSets(device_, &alloc_info, &descriptor_set);
        if (result != VK_SUCCESS) {
            return Error::OUT_OF_MEMORY;
        }
        cpu_set->set_descriptor_set(descriptor_set);
    }

    // Update descriptor set with buffer infos
    const auto& buffer_infos = cpu_set->buffer_infos();
    if (!buffer_infos.empty()) {
        std::vector<VkWriteDescriptorSet> writes;
        writes.reserve(buffer_infos.size());

        for (size_t i = 0; i < buffer_infos.size(); ++i) {
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = cpu_set->descriptor_set();
            write.dstBinding = static_cast<uint32_t>(i);
            write.dstArrayElement = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffer_infos[i];
            writes.push_back(write);
        }

        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    // Allocate command buffer
    VkCommandBufferAllocateInfo cmd_alloc_info{};
    cmd_alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_alloc_info.commandPool = command_pool_;
    cmd_alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc_info.commandBufferCount = 1;

    VkCommandBuffer cmd_buffer;
    VkResult result = vkAllocateCommandBuffers(device_, &cmd_alloc_info, &cmd_buffer);
    if (result != VK_SUCCESS) {
        return Error::OUT_OF_MEMORY;
    }

    // Begin command buffer
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd_buffer, &begin_info);

    // Bind pipeline
    vkCmdBindPipeline(cmd_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, cpu_pipeline->pipeline());

    // Bind descriptor set
    VkDescriptorSet desc_set = cpu_set->descriptor_set();
    vkCmdBindDescriptorSets(cmd_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            cpu_pipeline->pipeline_layout(), 0, 1,
                            &desc_set, 0, nullptr);

    // Dispatch
    vkCmdDispatch(cmd_buffer, workgroups[0], workgroups[1], workgroups[2]);

    // End command buffer
    vkEndCommandBuffer(cmd_buffer);

    // Submit
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd_buffer;

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    vkCreateFence(device_, &fence_info, nullptr, &fence);

    result = vkQueueSubmit(queue_, 1, &submit_info, fence);
    if (result != VK_SUCCESS) {
        vkDestroyFence(device_, fence, nullptr);
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd_buffer);
        return Error::NOT_SUPPORTED;
    }

    // Wait for completion
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);

    // Cleanup
    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd_buffer);

    return Error::SUCCESS;
}

void CpuBackend::barrier(PipelineStageFlags src, PipelineStageFlags dst) {}
void CpuBackend::wait_idle() { vkDeviceWaitIdle(device_); }
Error CpuBackend::wait_fence(void* fence, uint64_t timeout_ns) { return Error::SUCCESS; }

void CpuBackend::copy_buffer(Buffer* dst, Buffer* src, size_t size,
                             size_t dst_offset, size_t src_offset) {
    if (auto* cpu_dst = dynamic_cast<CpuBuffer*>(dst);
        auto* cpu_src = dynamic_cast<CpuBuffer*>(src)) {
        cpu_dst->copy_from(cpu_src, src_offset, dst_offset, size);
    }
}

void CpuBackend::copy_buffer_to_host(void* dst, const Buffer* src, size_t size, size_t offset) {
    if (auto* cpu_src = dynamic_cast<const CpuBuffer*>(src)) {
        cpu_src->copy_to_host(dst, offset, size);
    }
}

void CpuBackend::copy_host_to_buffer(Buffer* dst, const void* src, size_t size, size_t offset) {
    if (auto* cpu_dst = dynamic_cast<CpuBuffer*>(dst)) {
        cpu_dst->copy_from_host(src, offset, size);
    }
}

Tensor CpuBackend::quantize_q4_0(const Tensor& src) { return Tensor(); }
Tensor CpuBackend::quantize_q4_k(const Tensor& src) { return Tensor(); }
Tensor CpuBackend::quantize_q8_0(const Tensor& src) { return Tensor(); }
Tensor CpuBackend::dequantize(const Tensor& src) { return Tensor(); }

void CpuBackend::set_object_name(void* object, const char* name) {}
void CpuBackend::begin_debug_label(const char* name) {}
void CpuBackend::end_debug_label() {}

void* CpuBackend::map_buffer(Buffer* buffer, size_t offset, size_t size) {
    return buffer->map(offset, size);
}

void CpuBackend::unmap_buffer(Buffer* buffer) {
    buffer->unmap();
}

// CpuBuffer implementation
CpuBuffer::CpuBuffer(Backend* backend, const BufferDesc& desc) : Buffer(backend, desc) {
    printf("[MTiny] CpuBuffer::CpuBuffer: size=%zu, mappable=%d\n", desc.size, desc.mappable);
    fflush(stdout);
    data_ = std::make_unique<uint8_t[]>(desc.size);
    handle_ = data_.get();
    printf("[MTiny] CpuBuffer: host allocation done\n");
    fflush(stdout);

    // Create a real VkBuffer for descriptor binding
    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend);
    if (cpu_backend) {
        VkDevice device = cpu_backend->device();
        printf("[MTiny] CpuBuffer: creating VkBuffer\n");
        fflush(stdout);

        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = desc.size;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult result = vkCreateBuffer(device, &buffer_info, nullptr, &vk_buffer_);
        if (result != VK_SUCCESS) {
            printf("[MTiny] CpuBuffer: vkCreateBuffer failed: %d\n", result);
            fflush(stdout);
            vk_buffer_ = VK_NULL_HANDLE;
            return;
        }
        printf("[MTiny] CpuBuffer: VkBuffer created\n");
        fflush(stdout);

        VkMemoryRequirements mem_reqs;
        vkGetBufferMemoryRequirements(device, vk_buffer_, &mem_reqs);
        printf("[MTiny] CpuBuffer: mem_reqs.size=%zu, alignment=%zu, typeBits=%u\n", mem_reqs.size, mem_reqs.alignment, mem_reqs.memoryTypeBits);
        fflush(stdout);

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.allocationSize = mem_reqs.size;
        alloc_info.memoryTypeIndex = cpu_backend->find_memory_type(mem_reqs.memoryTypeBits,
                                                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        printf("[MTiny] CpuBuffer: memoryTypeIndex=%u\n", alloc_info.memoryTypeIndex);
        fflush(stdout);

        if (alloc_info.memoryTypeIndex == UINT32_MAX) {
            printf("[MTiny] CpuBuffer: find_memory_type failed!\n");
            fflush(stdout);
            vkDestroyBuffer(device, vk_buffer_, nullptr);
            vk_buffer_ = VK_NULL_HANDLE;
            return;
        }

        result = vkAllocateMemory(device, &alloc_info, nullptr, &vk_memory_);
        if (result == VK_SUCCESS) {
            vkBindBufferMemory(device, vk_buffer_, vk_memory_, 0);
            printf("[MTiny] CpuBuffer: VkBuffer memory bound\n");
            fflush(stdout);
        } else {
            printf("[MTiny] CpuBuffer: vkAllocateMemory failed: %d\n", result);
            fflush(stdout);
            vkDestroyBuffer(device, vk_buffer_, nullptr);
            vk_buffer_ = VK_NULL_HANDLE;
        }
    }
}

CpuBuffer::~CpuBuffer() {
    CpuBackend* cpu_backend = dynamic_cast<CpuBackend*>(backend_);
    if (cpu_backend && vk_buffer_ != VK_NULL_HANDLE) {
        VkDevice device = cpu_backend->device();
        vkDestroyBuffer(device, vk_buffer_, nullptr);
        if (vk_memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(device, vk_memory_, nullptr);
        }
    }
}

void* CpuBuffer::map(size_t offset, size_t size) {
    if (offset + size > desc_.size) return nullptr;
    mapped_ptr_ = data_.get() + offset;
    mapped_offset_ = offset;
    mapped_size_ = size;
    return mapped_ptr_;
}

void CpuBuffer::unmap() {
    mapped_ptr_ = nullptr;
}

void CpuBuffer::copy_from(Buffer* src, size_t src_offset, size_t dst_offset, size_t size) {
    if (auto* cpu_src = dynamic_cast<CpuBuffer*>(src)) {
        std::memcpy(data_.get() + dst_offset, cpu_src->data_.get() + src_offset, size);
    }
}

void CpuBuffer::copy_from_host(const void* src, size_t offset, size_t size) {
    printf("[MTiny] CpuBuffer::copy_from_host: offset=%zu, size=%zu, data_.get()=%p, desc_.size=%zu\n", offset, size, data_.get(), desc_.size);
    fflush(stdout);
    if (!data_) {
        printf("[MTiny] CpuBuffer::copy_from_host: ERROR - data_ is null!\n");
        fflush(stdout);
        return;
    }
    if (offset + size > desc_.size) {
        printf("[MTiny] CpuBuffer::copy_from_host: ERROR - offset+size (%zu) > desc_.size (%zu)!\n", offset + size, desc_.size);
        fflush(stdout);
        return;
    }
    std::memcpy(data_.get() + offset, src, size);
}

void CpuBuffer::copy_to_host(void* dst, size_t offset, size_t size) const {
    std::memcpy(dst, data_.get() + offset, size);
}

// Factory
Backend* create_cpu_backend() {
    return new CpuBackend();
}

} // namespace mtiny