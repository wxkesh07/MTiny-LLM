cmake_minimum_required(VERSION 3.22)
project(mtiny-jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Repository root: android/app/src/main/cpp -> 5 levels up.
set(MTINY_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../..")

# Build the engine (core + llama.cpp) as part of the app.
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(BUILD_CPU_BACKEND ON CACHE BOOL "" FORCE)
set(BUILD_VULKAN_BACKEND OFF CACHE BOOL "" FORCE)
set(BUILD_METAL_BACKEND OFF CACHE BOOL "" FORCE)
set(USE_SYSTEM_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)

add_subdirectory("${MTINY_ROOT}" "${CMAKE_BINARY_DIR}/mtiny")

add_library(mtiny-jni SHARED mtiny_jni.cpp)

target_link_libraries(mtiny-jni PRIVATE
    mtiny-core
    mtiny-cpu
    android
    log
)

target_compile_options(mtiny-jni PRIVATE -fexceptions -frtti -O3)
