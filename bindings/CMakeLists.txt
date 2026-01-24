cmake_minimum_required(VERSION 3.15)

# Set the project name
project(AutogradBindings LANGUAGES CXX)

# Build options (fallbacks when building bindings standalone)
option(AUTOGRAD_ENABLE_SIMD "Enable SIMD acceleration" ON)
option(AUTOGRAD_FAST_MATH "Enable fast-math (unsafe) optimizations" ON)
option(AUTOGRAD_USE_DOUBLE "Use double precision (AG_USE_DOUBLE)" OFF)

# Include FetchContent
include(FetchContent)

# Fetch pybind11
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG        v2.11.1  # Specify a version tag
)
FetchContent_MakeAvailable(pybind11)

# Find Python
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# Add the shared library with a different name to avoid conflicts
pybind11_add_module(pyautograd binding.cpp)

# Set compiler flags (Release only where applicable)
target_compile_features(pyautograd PRIVATE cxx_std_17)
target_compile_options(pyautograd PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>
    -pthread
)
if(AUTOGRAD_FAST_MATH)
    target_compile_options(pyautograd PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-ffast-math>
    )
endif()

if(AUTOGRAD_ENABLE_SIMD)
    target_compile_definitions(pyautograd PRIVATE AG_ENABLE_SIMD)
endif()

if(AUTOGRAD_USE_DOUBLE)
    target_compile_definitions(pyautograd PRIVATE AG_USE_DOUBLE)
endif()

if(APPLE)
    set_target_properties(pyautograd PROPERTIES
        OSX_ARCHITECTURES "x86_64;arm64"
    )
endif()

# Set output directory and rename the final output to autograd.so
set_target_properties(pyautograd PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/examples/python"
    OUTPUT_NAME "autograd"
    PREFIX ""
    SUFFIX ".so"
)

# Include directories
target_include_directories(pyautograd PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

# ---------------------------------------------------------------------------
# Installation of the Python extension module
# This installs the produced autograd.so into the site-packages directory.
# If CMAKE_INSTALL_PREFIX is set to a custom location, use that prefix
# instead of the system-wide Python site-packages.
# ---------------------------------------------------------------------------
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    # Use system Python site-packages if no custom prefix is set
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('platlib'))"
        OUTPUT_VARIABLE PYTHON_SITE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    
    if(PYTHON_SITE)
        message(STATUS "AutoGrad Python bindings will be installed to system site-packages: ${PYTHON_SITE}")
        install(TARGETS pyautograd
            LIBRARY DESTINATION ${PYTHON_SITE}
            ARCHIVE DESTINATION ${PYTHON_SITE}
            RUNTIME DESTINATION ${PYTHON_SITE}
        )
    else()
        message(WARNING "Could not determine Python site-packages path; autograd.so will not be installed")
    endif()
else()
    # Use custom prefix location for Python bindings
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import sysconfig; import os; print(os.path.join('lib', f'python{sysconfig.get_python_version()}', 'site-packages'))"
        OUTPUT_VARIABLE PYTHON_SITE_RELATIVE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    
    set(PYTHON_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/${PYTHON_SITE_RELATIVE}")
    message(STATUS "AutoGrad Python bindings will be installed to custom location: ${PYTHON_INSTALL_DIR}")
    install(TARGETS pyautograd
        LIBRARY DESTINATION ${PYTHON_SITE_RELATIVE}
        ARCHIVE DESTINATION ${PYTHON_SITE_RELATIVE}
        RUNTIME DESTINATION ${PYTHON_SITE_RELATIVE}
    )
endif()