# CPU Backend (Vulkan compute shaders via lavapipe or native CPU)

add_library(mtiny-cpu STATIC
    cpu_backend.cpp
    cpu_buffer.cpp
    cpu_shader.cpp
    cpu_pipeline.cpp
    cpu_graph.cpp
    cpu_descriptor_set.cpp
    kernels/matmul.cpp
    kernels/attention.cpp
    kernels/norm.cpp
    kernels/activation.cpp
    kernels/elementwise.cpp
    kernels/quantize.cpp
)

target_include_directories(mtiny-cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CMAKE_SOURCE_DIR}/core/include
    ${Vulkan_INCLUDE_DIR}
)

target_link_libraries(mtiny-cpu PRIVATE
    mtiny-core
    ${VULKAN_LIBRARIES}
)

# Shader compilation (GLSL -> SPIR-V)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    find_program(GLSLC glslc)
    if(GLSLC)
        # Compile compute shaders to SPIR-V
        file(GLOB GLSL_SHADERS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp.glsl)
        foreach(shader ${GLSL_SHADERS})
            get_filename_component(shader_name ${shader} NAME_WE)
            add_custom_command(
                OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv
                COMMAND ${GLSLC} -o ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv ${shader}
                DEPENDS ${shader}
                COMMENT "Compiling ${shader_name}.comp.glsl to SPIR-V"
            )
            list(APPEND SPIRV_SHADERS ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv)
        endforeach()

        add_custom_target(compile_cpu_shaders DEPENDS ${SPIRV_SHADERS})
        add_dependencies(mtiny-cpu compile_cpu_shaders)

        # Embed SPIR-V as resources
        target_sources(mtiny-cpu PRIVATE ${SPIRV_SHADERS})
    else()
        message(WARNING "glslc not found - shaders must be pre-compiled")
    endif()
elseif(MSVC)
    message(WARNING "Shader compilation on MSVC requires manual setup - use glslc from Vulkan SDK")
endif()

# Install
install(TARGETS mtiny-cpu
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)