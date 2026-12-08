cmake_minimum_required(VERSION 3.20)

# Core library
add_library(mtiny-core STATIC
    src/tensor.cpp
    src/buffer.cpp
    src/model.cpp
    src/context.cpp
    src/cpu_reference.cpp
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
    # Lets api.cpp call create_cpu_backend(); platforms that build mtiny-core
    # without the CPU backend (e.g. iOS until Metal lands) fall back to nullptr.
    target_compile_definitions(mtiny-core PRIVATE MTINY_HAS_CPU_BACKEND=1)
endif()

# Metal Backend (sources are not in this tree yet - see the guard in the root CMakeLists)
if(BUILD_METAL_BACKEND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/metal_backend.mm")
    add_subdirectory(src/metal)
endif()

# Vulkan Backend (sources are not in this tree yet)
if(BUILD_VULKAN_BACKEND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/vulkan_backend.cpp")
    add_subdirectory(src/vulkan)
endif()