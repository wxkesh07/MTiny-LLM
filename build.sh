#!/bin/bash
# Build script for MTiny-LLM on Linux/macOS

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"
PRESET="default"

echo "Building MTiny-LLM..."
echo "Project: ${PROJECT_DIR}"
echo "Build: ${BUILD_DIR}"

# Configure
cmake --preset="${PRESET}" -S "${PROJECT_DIR}" -B "${BUILD_DIR}"

# Build
cmake --build "${BUILD_DIR}" --preset=release --parallel

echo "Build successful!"
echo "Executables in: ${BUILD_DIR}/release"