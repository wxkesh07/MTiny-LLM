cmake_minimum_required(VERSION 3.20)
project(MTiny-LLM VERSION 0.1.0 LANGUAGES C CXX)

# C++17 required
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Policies
cmake_policy(SET CMP0077 NEW)  # option() honors normal variables
cmake_policy(SET CMP0063 NEW)  # Honor visibility properties

# Build type default
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Options
option(BUILD_CPU_BACKEND    "Build CPU compute shader backend" ON)
option(BUILD_METAL_BACKEND  "Build Metal backend (Apple only)" OFF)
option(BUILD_VULKAN_BACKEND "Build Vulkan backend" OFF)
option(BUILD_SHARED_LIBS    "Build shared libraries" OFF)
option(BUILD_BENCHMARKS     "Build benchmarks" OFF)
option(BUILD_TESTS          "Build tests" OFF)
option(BUILD_EXAMPLES       "Build examples" OFF)
option(USE_SYSTEM_VULKAN    "Use system Vulkan SDK" ON)

# The Metal and Vulkan backends are declared but their sources are not in this
# tree yet. Turning those options on would make add_subdirectory() fail, so a
# backend is only enabled on a platform when its sources actually exist.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core/src/metal/metal_backend.mm")
    set(MTINY_METAL_SOURCES_EXIST TRUE)
else()
    set(MTINY_METAL_SOURCES_EXIST FALSE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core/src/vulkan/vulkan_backend.cpp")
    set(MTINY_VULKAN_SOURCES_EXIST TRUE)
else()
    set(MTINY_VULKAN_SOURCES_EXIST FALSE)
endif()

# Platform detection
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    if(MTINY_METAL_SOURCES_EXIST)
        set(BUILD_METAL_BACKEND ON CACHE BOOL "Build Metal backend" FORCE)
    endif()
    if(NOT CMAKE_OSX_ARCHITECTURES)
        set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")
    endif()
endif()

if(ANDROID)
    set(BUILD_ANDROID ON CACHE BOOL "Build for Android" FORCE)
    set(BUILD_CPU_BACKEND ON CACHE BOOL "Build CPU backend" FORCE)
    if(MTINY_VULKAN_SOURCES_EXIST)
        set(BUILD_VULKAN_BACKEND ON CACHE BOOL "Build Vulkan backend" FORCE)
    endif()
endif()

if(IOS)
    set(BUILD_IOS ON CACHE BOOL "Build for iOS" FORCE)
    if(MTINY_METAL_SOURCES_EXIST)
        set(BUILD_METAL_BACKEND ON CACHE BOOL "Build Metal backend" FORCE)
    endif()
endif()

# Include cmake modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Find dependencies
find_package(Threads REQUIRED)

# Vulkan
if(BUILD_VULKAN_BACKEND OR BUILD_CPU_BACKEND)
    if(ANDROID)
        # The NDK ships the Vulkan headers and the platform loader, so the app
        # build does not need the desktop Vulkan SDK.
        set(VULKAN_INCLUDE_DIR
            "${CMAKE_ANDROID_NDK}/toolchains/llvm/prebuilt/${ANDROID_HOST_TAG}/sysroot/usr/include")
        set(VULKAN_LIBRARIES vulkan)
    elseif(USE_SYSTEM_VULKAN)
        find_package(Vulkan REQUIRED)
        set(VULKAN_INCLUDE_DIR ${Vulkan_INCLUDE_DIR})
        set(VULKAN_LIBRARIES ${Vulkan_LIBRARIES})
    else()
        # Could fetch Vulkan SDK via FetchContent
        find_package(Vulkan REQUIRED)
        set(VULKAN_INCLUDE_DIR ${Vulkan_INCLUDE_DIR})
        set(VULKAN_LIBRARIES ${Vulkan_LIBRARIES})
    endif()
endif()

# Metal (macOS/iOS only)
if(BUILD_METAL_BACKEND AND APPLE)
    find_library(METAL_FRAMEWORK Metal)
    find_library(METALKIT_FRAMEWORK MetalKit)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore)
endif()

# Disable ggml Vulkan backend to avoid issues on Windows without lavapipe
set(GGML_VULKAN OFF CACHE BOOL "ggml: use Vulkan" FORCE)

# llama.cpp submodule
add_subdirectory(third_party/llama.cpp)

# Core library
add_subdirectory(core)

# Benchmarks
if(BUILD_BENCHMARKS)
    add_subdirectory(bench)
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

# Examples
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Install (simplified - skip export for now)
install(TARGETS mtiny-core
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin
        INCLUDES DESTINATION include)

install(DIRECTORY core/include/ DESTINATION include/mtiny
        FILES_MATCHING PATTERN "*.h")