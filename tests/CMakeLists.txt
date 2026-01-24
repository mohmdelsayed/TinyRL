# Tests are included from parent CMakeLists.txt
# This file is only used for standalone test builds

cmake_minimum_required(VERSION 3.14)

project(autograd_tests LANGUAGES CXX)

# Enable testing
enable_testing()

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Add coverage flags if build type is Coverage
if(CMAKE_BUILD_TYPE STREQUAL "Coverage")
    option(COVERAGE "Enable coverage reporting" ON)
    if(COVERAGE)
        message(STATUS "Enabling coverage flags")
        add_compile_options(--coverage -O0 -g)
        add_link_options(--coverage)
    endif()
endif()

# Add compiler flags (Release-only)
option(AUTOGRAD_FAST_MATH "Enable fast-math (unsafe) optimizations" ON)
option(AUTOGRAD_USE_DOUBLE "Use double precision (AG_USE_DOUBLE)" OFF)
add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>)
if(AUTOGRAD_FAST_MATH)
    add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-ffast-math>)
endif()
if(AUTOGRAD_USE_DOUBLE)
    add_compile_definitions(AG_USE_DOUBLE)
endif()

# Link to the autograd interface library if building as part of main project
if(TARGET autograd)
    set(AUTOGRAD_TARGET autograd)
else()
    # Standalone build - create interface library
    add_library(autograd_lib INTERFACE)
    target_include_directories(autograd_lib INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
    )
    set(AUTOGRAD_TARGET autograd_lib)
endif()

find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

include(GoogleTest)

add_executable(test_operations test_operations.cpp)
target_link_libraries(test_operations PRIVATE ${AUTOGRAD_TARGET} GTest::GTest GTest::Main)
add_test(NAME test_operations COMMAND test_operations)
gtest_discover_tests(test_operations)

add_executable(test_mlps test_mlps.cpp)
target_link_libraries(test_mlps PRIVATE ${AUTOGRAD_TARGET} GTest::GTest GTest::Main)
add_test(NAME test_mlps COMMAND test_mlps)
gtest_discover_tests(test_mlps)

add_executable(test_cnns test_cnns.cpp)
target_link_libraries(test_cnns PRIVATE ${AUTOGRAD_TARGET} GTest::GTest GTest::Main)
add_test(NAME test_cnns COMMAND test_cnns)
gtest_discover_tests(test_cnns)

add_executable(test_error_handling test_error_handling.cpp)
target_link_libraries(test_error_handling PRIVATE ${AUTOGRAD_TARGET} GTest::GTest GTest::Main)
add_test(NAME test_error_handling COMMAND test_error_handling)
gtest_discover_tests(test_error_handling)
# Benchmark executable (not a test, run manually)
add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark PRIVATE ${AUTOGRAD_TARGET})