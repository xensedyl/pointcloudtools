cmake_minimum_required(VERSION 3.20)
project(pct_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    add_compile_options(/W3 /utf-8 /bigobj)
    add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
endif()

find_package(Open3D REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(PCT_SOURCES
    src/filter_ops.cpp
    src/basic_ops.cpp
    src/segmentation_ops.cpp
    src/registration_ops.cpp
    src/feature_ops.cpp
    src/fitting_ops.cpp
)

pybind11_add_module(pct_core
    bindings/pybind_module.cpp
    ${PCT_SOURCES}
)

target_include_directories(pct_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(pct_core PRIVATE
    Open3D::Open3D
)

set_target_properties(pct_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../
)
