#!/usr/bin/env bash
#
# Builds mtiny-core (and llama.cpp) as iOS static libraries and stages them
# where project.yml expects them: ios/libmtiny/lib.
#
# Requires macOS + Xcode. Run from anywhere:
#   ./ios/build-core.sh
#
# Note: the Metal backend is not implemented in this repository yet, so the
# engine links but reports "No compute backend is available" at runtime.

set -euo pipefail

IOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$IOS_DIR/.." && pwd)"
BUILD_DIR="$IOS_DIR/ios-core"
LIB_DIR="$IOS_DIR/libmtiny/lib"

# Vulkan is not available on iOS; keep the CPU/Vulkan backends out of this build
# so mtiny-core links without the Vulkan SDK.
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -G Xcode \
    -DCMAKE_SYSTEM_NAME=iOS \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DBUILD_CPU_BACKEND=OFF \
    -DBUILD_VULKAN_BACKEND=OFF \
    -DBUILD_METAL_BACKEND=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_TESTS=OFF \
    -DBUILD_BENCHMARKS=OFF \
    -DGGML_METAL=OFF \
    -DLLAMA_CURL=OFF

cmake --build "$BUILD_DIR" --config Release --target mtiny-core -- -arch arm64

mkdir -p "$LIB_DIR"
find "$BUILD_DIR" -name '*.a' -exec cp -f {} "$LIB_DIR"/ \;

echo "Staged static libraries:"
ls -1 "$LIB_DIR"
