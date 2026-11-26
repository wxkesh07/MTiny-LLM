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

# Platform detection
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(BUILD_METAL_BACKEND ON CACHE BOOL "Build Metal backend" FORCE)
    if(NOT CMAKE_OSX_ARCHITECTURES)
        set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")
    endif()
endif()

if(ANDROID)
    set(BUILD_ANDROID ON CACHE BOOL "Build for Android" FORCE)
    set(BUILD_VULKAN_BACKEND ON CACHE BOOL "Build Vulkan backend" FORCE)
    set(BUILD_CPU_BACKEND ON CACHE BOOL "Build CPU backend" FORCE)
endif()

if(IOS)
    set(BUILD_IOS ON CACHE BOOL "Build for iOS" FORCE)
    set(BUILD_METAL_BACKEND ON CACHE BOOL "Build Metal backend" FORCE)
endif()

# Include cmake modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Find dependencies
find_package(Threads REQUIRED)

# Vulkan
if(BUILD_VULKAN_BACKEND OR BUILD_CPU_BACKEND)
    if(USE_SYSTEM_VULKAN)
        find_package(Vulkan REQUIRED)
    else()
        # Could fetch Vulkan SDK via FetchContent
        find_package(Vulkan REQUIRED)
    endif()
endif()

# Metal (macOS/iOS only)
if(BUILD_METAL_BACKEND AND APPLE)
    find_library(METAL_FRAMEWORK Metal)
    find_library(METALKIT_FRAMEWORK MetalKit)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore)
endif()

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