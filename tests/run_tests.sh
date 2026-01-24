#!/bin/bash

set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build}"

if [ ! -d "$BUILD_DIR" ] || [ ! -w "$BUILD_DIR" ]; then
	BUILD_DIR="build_local"
fi

ctest --test-dir "$BUILD_DIR" --output-on-failure