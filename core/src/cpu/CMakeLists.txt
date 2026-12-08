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
    ${CMAKE_CURRENT_BINARY_DIR}/shaders  # For embedded SPIR-V headers
)

# Fix PDB conflict for MSVC
if(MSVC)
    target_compile_options(mtiny-cpu PRIVATE /FS)
endif()

target_link_libraries(mtiny-cpu PRIVATE
    mtiny-core
    ${VULKAN_LIBRARIES}
)

# Shader compilation (GLSL -> SPIR-V) - Cross-platform
find_program(GLSLC_EXECUTABLE
    NAMES glslc glslc.exe
    PATHS
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/bin"
        "/usr/bin"
        "/usr/local/bin"
        "/opt/homebrew/bin"
    DOC "GLSL to SPIR-V compiler (from Vulkan SDK)"
)

if(GLSLC_EXECUTABLE)
    message(STATUS "Found glslc: ${GLSLC_EXECUTABLE}")

    # Compile compute shaders to SPIR-V
    file(GLOB GLSL_SHADERS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp.glsl)
    foreach(shader ${GLSL_SHADERS})
        get_filename_component(shader_name ${shader} NAME_WE)

        # Output .spv file
        set(spv_output ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv)
        add_custom_command(
            OUTPUT ${spv_output}
            COMMAND ${GLSLC_EXECUTABLE} -fshader-stage=compute --target-spv=spv1.3 -o ${spv_output} ${shader}
            DEPENDS ${shader}
            COMMENT "Compiling ${shader_name}.comp.glsl to SPIR-V"
            VERBATIM
        )

        # Also generate C++ header + implementation with embedded SPIR-V
        set(inc_output ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv.h)
        set(impl_output ${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.spv.cpp)
        add_custom_command(
            OUTPUT ${inc_output} ${impl_output}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
            COMMAND ${CMAKE_COMMAND} -E env
                SHADER_FILE=${spv_output}
                HEADER_FILE=${inc_output}
                IMPL_FILE=${impl_output}
                VAR_NAME=${shader_name}_spv
                SHADER_NAME=${shader_name}
                ${CMAKE_COMMAND} -P ${CMAKE_SOURCE_DIR}/cmake/embed_spirv.cmake
            DEPENDS ${spv_output}
            COMMENT "Embedding ${shader_name}.spv as C++ header/impl"
            VERBATIM
        )

        list(APPEND SPIRV_SHADERS ${spv_output})
        list(APPEND SPIRV_HEADERS ${inc_output})
        list(APPEND SPIRV_IMPLS ${impl_output})
    endforeach()

    add_custom_target(compile_cpu_shaders DEPENDS ${SPIRV_SHADERS} ${SPIRV_HEADERS} ${SPIRV_IMPLS})
    add_dependencies(mtiny-cpu compile_cpu_shaders)

    # Add generated implementation files to target
    target_sources(mtiny-cpu PRIVATE ${SPIRV_IMPLS})

    # Include generated headers
    target_include_directories(mtiny-cpu PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/shaders)

else()
    message(WARNING "glslc not found - shaders must be pre-compiled. Set VULKAN_SDK environment variable.")
    # Fallback: check if pre-compiled shaders exist
    file(GLOB PRECOMPILED_SHADERS ${CMAKE_CURRENT_BINARY_DIR}/shaders/*.spv)
    if(PRECOMPILED_SHADERS)
        message(STATUS "Found pre-compiled SPIR-V shaders")
    endif()
endif()

# Install
install(TARGETS mtiny-cpu
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/shaders/
        DESTINATION share/mtiny/shaders
        FILES_MATCHING PATTERN "*.comp.glsl")