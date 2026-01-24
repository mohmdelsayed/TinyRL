cmake_minimum_required(VERSION 3.15)

# Set the project name
project(StreamACBindings LANGUAGES CXX)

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
pybind11_add_module(pystream_x stream_x_binding.cpp)

# Set compiler flags
target_compile_features(pystream_x PRIVATE cxx_std_17)
target_compile_options(pystream_x PRIVATE
    -O3
    -ffast-math
    -pthread
)

if(APPLE)
    set_target_properties(pystream_x PROPERTIES
        OSX_ARCHITECTURES "x86_64;arm64"
    )
endif()

# Set output directory and rename the final output to stream_x.so
set_target_properties(pystream_x PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../python"
    OUTPUT_NAME "stream_x"
    PREFIX ""
    SUFFIX ".so"
)

# Include directories
target_include_directories(pystream_x PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
)

# Link to stream_ac
target_link_libraries(pystream_x PRIVATE stream_x)

# ---------------------------------------------------------------------------
# Installation of the Python extension module
# This installs the produced stream_x.so into the site-packages directory.
# If CMAKE_INSTALL_PREFIX is set to a custom location, use that prefix
# instead of the system-wide Python site-packages.
# ---------------------------------------------------------------------------
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    # Use user Python site-packages if no custom prefix is set
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('platlib', scheme='posix_user'))"
        OUTPUT_VARIABLE PYTHON_SITE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    
    if(PYTHON_SITE)
        message(STATUS "stream_x Python bindings will be installed to user site-packages: ${PYTHON_SITE}")
        install(TARGETS pystream_x
            LIBRARY DESTINATION ${PYTHON_SITE}
            ARCHIVE DESTINATION ${PYTHON_SITE}
            RUNTIME DESTINATION ${PYTHON_SITE}
        )
    else()
        message(WARNING "Could not determine Python site-packages path; stream_x.so will not be installed")
    endif()
else()
    # Use custom prefix location for Python bindings
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import sysconfig; import os; print(os.path.join('lib', f'python{sysconfig.get_python_version()}', 'site-packages'))"
        OUTPUT_VARIABLE PYTHON_SITE_RELATIVE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    
    set(PYTHON_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/${PYTHON_SITE_RELATIVE}")
    message(STATUS "stream_x Python bindings will be installed to custom location: ${PYTHON_INSTALL_DIR}")
    install(TARGETS pystream_x
        LIBRARY DESTINATION ${PYTHON_SITE_RELATIVE}
        ARCHIVE DESTINATION ${PYTHON_SITE_RELATIVE}
        RUNTIME DESTINATION ${PYTHON_SITE_RELATIVE}
    )
endif()
