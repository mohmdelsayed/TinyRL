#!/bin/bash
# ==============================================================================
# TinyRL Installation Script
# ==============================================================================
# Builds and installs TinyRL with optional Python bindings and Stream-X module.
# Run with --help to see all available options.
# ==============================================================================

set -e

echo "🚀 TinyRL Installation Script"
echo "================================"

# Default values
BUILD_TYPE="Release"
INSTALL_PREFIX="$HOME/.local"
USER_SET_PREFIX=0
BUILD_EXAMPLES=ON
BUILD_TESTS=ON
BUILD_BINDINGS=OFF
BUILD_STREAM_X=OFF
BUILD_STREAM_X_BINDINGS=OFF
ENABLE_SIMD=ON
ENABLE_COVERAGE=OFF
USE_DOUBLE=OFF
FAST_MATH=ON

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --build-type)
            BUILD_TYPE="$2"
            shift 2
            ;;
        --prefix)
            INSTALL_PREFIX="$2"
            USER_SET_PREFIX=1
            shift 2            ;;
        --system-prefix)
            INSTALL_PREFIX="/usr/local"
            USER_SET_PREFIX=1
            shift            ;;
        --no-examples)
            BUILD_EXAMPLES=OFF
            shift
            ;;
        --no-tests)
            BUILD_TESTS=OFF
            shift
            ;;
        --with-bindings)
            BUILD_BINDINGS=ON
            shift
            ;;
        --with-stream-x)
            BUILD_STREAM_X=ON
            shift
            ;;
        --with-stream-x-bindings)
            BUILD_STREAM_X=ON
            BUILD_STREAM_X_BINDINGS=ON
            shift
            ;;
        --no-simd)
            ENABLE_SIMD=OFF
            shift
            ;;
        --no-fast-math)
            FAST_MATH=OFF
            shift
            ;;
        --fast-math)
            FAST_MATH=ON
            shift
            ;;
        --use-double)
            USE_DOUBLE=ON
            shift
            ;;
        --coverage)
            ENABLE_COVERAGE=ON
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --build-type TYPE     Build type (Debug|Release) [default: Release]"
            echo "  --prefix PATH         Installation prefix [default: \$HOME/.local]"
            echo "  --system-prefix       Install to /usr/local (requires sudo)"
            echo "  --no-examples         Don't build examples"
            echo "  --no-tests            Don't build tests"
            echo "  --with-bindings       Build Python bindings (writes autograd.so to examples/python + installs)"
            echo "  --with-stream-x       Build Stream-X module"
            echo "  --with-stream-x-bindings  Stream-X + Python bindings"
            echo "  --no-simd             Disable SIMD acceleration (enabled by default)"
            echo "  --no-fast-math        Disable fast-math (enabled by default)"
            echo "  --fast-math           Enable fast-math explicitly"
            echo "  --use-double          Use double precision (AG_USE_DOUBLE)"
            echo "  --coverage            Enable code coverage instrumentation"
            echo "  --help                Show this help"
            echo ""
            echo "Examples:"
            echo "  $0                    # Basic installation (C++ only, SIMD enabled)"
            echo "  $0 --with-bindings   # Install with Python bindings"
            echo "  $0 --with-stream-x   # Install with Stream-X (actor-critic RL)"
            echo "  $0 --no-simd         # Install without SIMD acceleration"
            echo "  $0 --build-type Debug --with-bindings  # Debug build with Python"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "Configuration:"
echo "  Build type: $BUILD_TYPE"
echo "  Install prefix: $INSTALL_PREFIX"
echo "  Build examples: $BUILD_EXAMPLES"
echo "  Build tests: $BUILD_TESTS"
echo "  Build bindings: $BUILD_BINDINGS"
echo "  Build Stream-X: $BUILD_STREAM_X"
echo "  Build Stream-X bindings: $BUILD_STREAM_X_BINDINGS"
echo "  SIMD acceleration: $ENABLE_SIMD"
echo "  Code coverage: $ENABLE_COVERAGE"
echo "  Use double precision: $USE_DOUBLE"
echo "  Fast-math: $FAST_MATH"
echo

# If no explicit prefix was provided, prefer installing into an active Conda environment
if [ "$USER_SET_PREFIX" -eq 0 ] && [ -n "$CONDA_PREFIX" ]; then
    INSTALL_PREFIX="$CONDA_PREFIX"
    echo "ℹ️  No --prefix provided; using active Conda environment: $INSTALL_PREFIX"
fi

# Check for CMake
if ! command -v cmake &> /dev/null; then
    echo "❌ CMake not found. Please install CMake 3.14 or higher."
    echo "   Tips:"
    echo "   - Homebrew: brew install cmake"
    echo "   - Conda:    conda install -c conda-forge cmake"
    echo "   - Pip:      python3 -m pip install cmake"
    exit 1
fi

# Check for Python requirements if bindings are enabled
if [ "$BUILD_BINDINGS" = "ON" ]; then
    if ! command -v python3 &> /dev/null; then
        echo "❌ Python3 not found. Python bindings require Python 3.8+."
        exit 1
    fi
    
    # Check if Python development headers are available
    if ! python3 -c "import sysconfig; print(sysconfig.get_path('include'))" &> /dev/null; then
        echo "⚠️  Warning: Python development headers may not be installed."
        echo "   On Ubuntu/Debian: sudo apt install python3-dev"
        echo "   On macOS: Install Xcode command line tools"
        echo "   On CentOS/RHEL: sudo yum install python3-devel"
    fi
fi

# Create build directory
BUILD_DIR="build"
if [ -d "$BUILD_DIR" ]; then
    echo "🧹 Cleaning existing build directory..."
    rm -rf "$BUILD_DIR"
fi

mkdir "$BUILD_DIR"
cd "$BUILD_DIR"

# Set up coverage flags if enabled
COVERAGE_FLAGS=""
if [ "$ENABLE_COVERAGE" = "ON" ]; then
    COVERAGE_FLAGS="-DCMAKE_CXX_FLAGS=--coverage -DCMAKE_C_FLAGS=--coverage -DCMAKE_EXE_LINKER_FLAGS=--coverage"
fi

echo "🔧 Configuring project..."
cmake .. \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
    -DAUTOGRAD_BUILD_EXAMPLES="$BUILD_EXAMPLES" \
    -DAUTOGRAD_BUILD_TESTS="$BUILD_TESTS" \
    -DAUTOGRAD_BUILD_BINDINGS="$BUILD_BINDINGS" \
    -DAUTOGRAD_BUILD_STREAM_X="$BUILD_STREAM_X" \
    -DAUTOGRAD_ENABLE_SIMD="$ENABLE_SIMD" \
    -DAUTOGRAD_FAST_MATH="$FAST_MATH" \
    -DAUTOGRAD_USE_DOUBLE="$USE_DOUBLE" \
    -DSTREAM_X_BUILD_BINDINGS="$BUILD_STREAM_X_BINDINGS" \
    $COVERAGE_FLAGS

echo "🏗️ Building project..."
cmake --build . --config "$BUILD_TYPE" -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

if [ "$BUILD_TESTS" = "ON" ]; then
    echo "🧪 Running tests..."
    ctest --output-on-failure
fi

echo "📦 Installing project..."
# Ensure install prefix exists or can be created
if [ ! -d "$INSTALL_PREFIX" ]; then
    echo "   Creating install prefix: $INSTALL_PREFIX"
    if ! mkdir -p "$INSTALL_PREFIX" 2>/dev/null; then
        echo "❌ Cannot create $INSTALL_PREFIX. Either run with a writable --prefix (e.g., \"--prefix $HOME/.local\" or your Conda env) or use --system-prefix with sudo for system locations."
        echo "   Example: sh install.sh --with-stream-x --with-bindings --with-stream-x-bindings --prefix \"$HOME/.local\""
        exit 1
    fi
fi
cmake --install . --config "$BUILD_TYPE" --prefix "$INSTALL_PREFIX"

echo "✅ Installation complete!"
echo ""
echo "📝 To use TinyRL in your CMake project:"
echo "   find_package(AutoGrad REQUIRED)"
echo "   target_link_libraries(your_target AutoGrad::autograd)"
echo ""
echo "📚 Documentation: https://mohmdelsayed.github.io/TinyRL/"
