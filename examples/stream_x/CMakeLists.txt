cmake_minimum_required(VERSION 3.14)

project(StreamAC VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Add compiler flags
add_compile_options(-O3 -ffast-math)

# Option to build Python bindings
option(STREAM_X_BUILD_BINDINGS "Build Python bindings for Stream-X" OFF)

# Create header-only library for StreamAC
add_library(stream_x INTERFACE)

# Include directories - use BEFORE to ensure local headers take precedence over system-installed ones
target_include_directories(stream_x BEFORE INTERFACE 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

# Link to AutoGrad: if building inside the AutoGrad tree we already have the target
if(TARGET autograd)
    message(STATUS "StreamAC: linking to in-tree autograd target")
    target_link_libraries(stream_x INTERFACE autograd)
else()
    find_package(AutoGrad REQUIRED)
    message(STATUS "StreamAC: using installed AutoGrad package")
    target_link_libraries(stream_x INTERFACE AutoGrad::autograd)
endif()

# Move the CartPole example here
add_executable(stream_ac_cartpole_continuous minimal_ac_cartpole_continuous.cpp)
# Link only against stream_x; it already carries AutoGrad dependency (AutoGrad::autograd)
target_link_libraries(stream_ac_cartpole_continuous PRIVATE stream_x)

# Discrete CartPole example
add_executable(stream_ac_cartpole_discrete minimal_ac_cartpole_discrete.cpp)
target_link_libraries(stream_ac_cartpole_discrete PRIVATE stream_x)

# Q-learning (StreamQ) CartPole example
add_executable(stream_q_cartpole minimal_q_cartpole.cpp)
target_link_libraries(stream_q_cartpole PRIVATE stream_x)

# SARSA (StreamSARSA) CartPole example
add_executable(stream_sarsa_cartpole minimal_sarsa_cartpole.cpp)
target_link_libraries(stream_sarsa_cartpole PRIVATE stream_x)

# Q-learning (StreamQ) Pong example with Atari preprocessing
add_executable(minimal_q_pong minimal_q_pong.cpp)
target_link_libraries(minimal_q_pong PRIVATE stream_x)

# Minimal RAM test
add_executable(minimal_q_pong_ram minimal_q_pong_ram.cpp)
target_link_libraries(minimal_q_pong_ram PRIVATE stream_x)

# GUI visualization with GLFW (optional - only if GLFW is available)
find_package(glfw3 QUIET)
if(glfw3_FOUND)
    add_executable(visualize_pong_gui visualize_pong_gui.cpp)
    target_link_libraries(visualize_pong_gui PRIVATE stream_x glfw)
        
    if(APPLE)
        target_link_libraries(visualize_pong_gui PRIVATE "-framework OpenGL")
    else()
        target_link_libraries(visualize_pong_gui PRIVATE GL)
    endif()
    message(STATUS "Building GUI visualization (GLFW found)")
else()
    message(STATUS "GLFW not found - skipping GUI visualization. Install with: brew install glfw (macOS)")
endif()

# Python bindings
if(STREAM_X_BUILD_BINDINGS)
    add_subdirectory(bindings)
endif()

# Install targets
install(DIRECTORY src/ DESTINATION include/stream_x
    FILES_MATCHING PATTERN "*.h")

install(TARGETS stream_x
    EXPORT StreamACTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

# Generate and install config files
include(CMakePackageConfigHelpers)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/StreamACConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/StreamACConfig.cmake"
    INSTALL_DESTINATION lib/cmake/StreamAC
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/StreamACConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/StreamACConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/StreamACConfigVersion.cmake"
    DESTINATION lib/cmake/StreamAC
)

install(EXPORT StreamACTargets
    FILE StreamACTargets.cmake
    NAMESPACE StreamAC::
    DESTINATION lib/cmake/StreamAC
)
