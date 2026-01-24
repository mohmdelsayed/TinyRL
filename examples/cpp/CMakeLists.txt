cmake_minimum_required(VERSION 3.14)

project(AutogradExamples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

add_compile_options(-O3 -ffast-math)

# Link to the autograd interface library if building as part of main project
if(TARGET autograd)
    set(AUTOGRAD_TARGET autograd)
else()
    # Standalone build - include headers directly
    include_directories(../../src)
    add_library(autograd_local INTERFACE)
    target_include_directories(autograd_local INTERFACE ../../src)
    set(AUTOGRAD_TARGET autograd_local)
endif()

add_executable(minimal_operations minimal_operations.cpp)
target_link_libraries(minimal_operations PRIVATE ${AUTOGRAD_TARGET})

add_executable(minimal_network_mlp minimal_network_mlp.cpp)
target_link_libraries(minimal_network_mlp PRIVATE ${AUTOGRAD_TARGET})

add_executable(minimal_network_cnn minimal_network_cnn.cpp)
target_link_libraries(minimal_network_cnn PRIVATE ${AUTOGRAD_TARGET})