# Vulkan Backend (Discrete GPU - NVIDIA/AMD/Intel)

find_package(Vulkan REQUIRED)

add_library(mtiny-vulkan STATIC
    vulkan_backend.cpp
    vulkan_buffer.cpp
    vulkan_shader.cpp
    vulkan_pipeline.cpp
    vulkan_graph.cpp
    vulkan_descriptor.cpp
    vulkan_memory.cpp
    kernels/spirv_kernels.cpp  # Embedded SPIR-V
)

target_include_directories(mtiny-vulkan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/core/include
    ${Vulkan_INCLUDE_DIRS}
)

target_link_libraries(mtiny-vulkan PRIVATE
    mtiny-core
    ${Vulkan_LIBRARIES}
)

# SPIR-V shaders are pre-compiled and embedded
file(GLOB SPIRV_SHADERS ${CMAKE_CURRENT_SOURCE_DIR}/spirv/*.spv)
if(SPIRV_SHADERS)
    target_sources(mtiny-vulkan PRIVATE ${SPIRV_SHADERS})
else()
    message(WARNING "No SPIR-V shaders found in ${CMAKE_CURRENT_SOURCE_DIR}/spirv/")
endif()

# Android specifics
if(ANDROID)
    target_link_libraries(mtiny-vulkan PRIVATE
        android
        log
    )
    # Enable VK_ANDROID_external_memory_android_hardware_buffer
    target_compile_definitions(mtiny-vulkan PRIVATE
        MTINY_VK_ANDROID_HARDWARE_BUFFER=1
    )
endif()

# Windows specifics
if(WIN32)
    target_link_libraries(mtiny-vulkan PRIVATE
        vulkan-1
    )
endif()

install(TARGETS mtiny-vulkan
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)