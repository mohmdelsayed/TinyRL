# ==============================================================================
# TinyRL: Minimal C++ Deep Learning for Real-Time Reinforcement Learning
# ==============================================================================
# Header-only library with optional Python bindings and streaming RL algorithms.
# 
# Build options:
#   -DAUTOGRAD_BUILD_EXAMPLES=ON     Build example programs
#   -DAUTOGRAD_BUILD_TESTS=ON        Build test suite
#   -DAUTOGRAD_BUILD_BINDINGS=ON     Build Python bindings (pybind11)
#   -DAUTOGRAD_BUILD_STREAM_X=ON     Build Stream-X RL module
#   -DAUTOGRAD_ENABLE_SIMD=ON        Enable SIMD acceleration (default)
#   -DAUTOGRAD_EMBEDDED=ON           Embedded mode (AG_EMBEDDED define)
# ==============================================================================

cmake_minimum_required(VERSION 3.14)

# Set policy to silence pybind11 warning about FindPythonInterp/FindPythonLibs
if(POLICY CMP0148)
    cmake_policy(SET CMP0148 OLD)
endif()

project(AutoGrad VERSION 1.1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Header-only library must be declared before setting its compile definitions
add_library(autograd INTERFACE)

# Compiler tuning (Release only, interface for consumers)
option(AUTOGRAD_FAST_MATH "Enable fast-math (unsafe) optimizations" ON)
target_compile_options(autograd INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>
)
if(AUTOGRAD_FAST_MATH)
    target_compile_options(autograd INTERFACE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-ffast-math>
    )
endif()

# Enable SIMD acceleration
option(AUTOGRAD_ENABLE_SIMD "Enable SIMD acceleration" ON)
if(AUTOGRAD_ENABLE_SIMD)
    message(STATUS "AutoGrad: SIMD acceleration enabled")
    target_compile_definitions(autograd INTERFACE AG_ENABLE_SIMD)
else()
    message(STATUS "AutoGrad: SIMD acceleration disabled")
endif()

# Precision
option(AUTOGRAD_USE_DOUBLE "Use double precision (AG_USE_DOUBLE)" OFF)
if(AUTOGRAD_USE_DOUBLE)
    message(STATUS "AutoGrad: Using float64 (AG_USE_DOUBLE)")
    target_compile_definitions(autograd INTERFACE AG_USE_DOUBLE)
else()
    message(STATUS "AutoGrad: Using float32")
endif()

# Include directories
# Add both src/ directly AND the root directory (which has autograd -> src symlink)
# This allows both #include <matrix.h> and #include <autograd/matrix.h> to work
# Use BEFORE to ensure local headers take precedence over system-installed ones
target_include_directories(autograd BEFORE INTERFACE 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
    $<INSTALL_INTERFACE:include/autograd>
)

# Install headers
install(DIRECTORY src/ DESTINATION include/autograd
    FILES_MATCHING PATTERN "*.h")

# Install the library
install(TARGETS autograd
    EXPORT AutoGradTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

# Generate and install config files
include(CMakePackageConfigHelpers)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AutoGradConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/AutoGradConfig.cmake"
    INSTALL_DESTINATION lib/cmake/AutoGrad
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/AutoGradConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/AutoGradConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/AutoGradConfigVersion.cmake"
    DESTINATION lib/cmake/AutoGrad
)

install(EXPORT AutoGradTargets
    FILE AutoGradTargets.cmake
    NAMESPACE AutoGrad::
    DESTINATION lib/cmake/AutoGrad
)

# Optional: Build examples and tests
option(AUTOGRAD_BUILD_EXAMPLES "Build examples" ON)
option(AUTOGRAD_BUILD_TESTS "Build tests" ON)
option(AUTOGRAD_BUILD_BINDINGS "Build Python bindings" OFF)
option(AUTOGRAD_BUILD_STREAM_X "Build Stream-X extension" OFF)
option(AUTOGRAD_EMBEDDED "Enable embedded mode (AG_EMBEDDED)" OFF)

if(AUTOGRAD_EMBEDDED)
    message(STATUS "AutoGrad: Embedded mode enabled (AG_EMBEDDED)")
    target_compile_definitions(autograd INTERFACE AG_EMBEDDED)
endif()

if(AUTOGRAD_BUILD_EXAMPLES)
    add_subdirectory(examples/cpp)
endif()

if(AUTOGRAD_BUILD_STREAM_X)
    add_subdirectory(examples/stream_x)
endif()

if(AUTOGRAD_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(AUTOGRAD_BUILD_BINDINGS)
    add_subdirectory(bindings)
endif()
