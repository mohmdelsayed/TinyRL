#!/bin/bash

set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build}"

if [ -d "$BUILD_DIR" ] && [ ! -w "$BUILD_DIR" ]; then
    echo "Build dir '$BUILD_DIR' is not writable; using 'build_local' instead." >&2
    BUILD_DIR="build_local"
fi

# Remove the build directory if it exists
if [ -d "$BUILD_DIR" ]; then
    rm -rf "$BUILD_DIR"
fi

# Create a new build directory
mkdir -p "$BUILD_DIR"

# Change to the build directory
cd "$BUILD_DIR"

# Run CMake to configure the project
cmake ..

# Build the project
cmake --build .