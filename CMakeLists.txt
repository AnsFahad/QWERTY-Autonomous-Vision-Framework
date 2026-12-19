cmake_minimum_required(VERSION 3.16)
project(qwerty_vision_framework VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimization flags
if(MSVC)
    add_compile_options(/O2 /W4 /fp:fast)
else()
    add_compile_options(-O3 -Wall -Wextra -funroll-loops)
endif()

# Core sources
set(QWERTY_SOURCES
    src/historical_iou_tracker.cpp
    src/anomaly_detector.cpp
    src/c_api.cpp
)

# Shared library for Python C-bindings
add_library(qwerty_core SHARED ${QWERTY_SOURCES})
target_include_directories(qwerty_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MINGW)
    # Match the file name the Python bridge loads and avoid runtime DLL dependencies
    set_target_properties(qwerty_core PROPERTIES PREFIX "")
    target_link_options(qwerty_core PRIVATE -static)
endif()

# Benchmark standalone executable
add_executable(qwerty_benchmark
    src/historical_iou_tracker.cpp
    src/anomaly_detector.cpp
    src/main_benchmark.cpp
)
target_include_directories(qwerty_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
