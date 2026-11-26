cmake_minimum_required(VERSION 3.20)

# Core library
add_library(mtiny-core STATIC
    src/tensor.cpp
    src/buffer.cpp
    src/model.cpp
    src/context.cpp
    src/api.cpp
)

target_include_directories(mtiny-core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include/mtiny>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(mtiny-core
    PUBLIC
        llama        # From llama.cpp submodule
        Threads::Threads
        ${VULKAN_LIBRARIES}
)

# Compile options
target_compile_options(mtiny-core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive->
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor>
)

# Position independent code
set_target_properties(mtiny-core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# CPU Backend
if(BUILD_CPU_BACKEND)
    add_subdirectory(src/cpu)
endif()

# Metal Backend
if(BUILD_METAL_BACKEND)
    add_subdirectory(src/metal)
endif()

# Vulkan Backend
if(BUILD_VULKAN_BACKEND)
    add_subdirectory(src/vulkan)
endif()