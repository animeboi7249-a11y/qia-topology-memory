cmake_minimum_required(VERSION 3.16)
project(qia_topology_memory VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(qia_topology_memory INTERFACE)
target_include_directories(qia_topology_memory INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
if(MSVC)
    target_compile_options(qia_topology_memory INTERFACE /utf-8 /W4)
else()
    target_compile_options(qia_topology_memory INTERFACE -Wall -Wextra)
endif()

option(QIA_MEMORY_BUILD_TESTS "Build unit tests" ON)
option(QIA_MEMORY_BUILD_EXAMPLES "Build runnable demo and benchmarks" ON)

if(QIA_MEMORY_BUILD_EXAMPLES)
    add_executable(qia_memory_demo examples/demo.cpp)
    target_link_libraries(qia_memory_demo PRIVATE qia_topology_memory)

    add_executable(qia_memory_bench benchmarks/bench_scale.cpp)
    target_link_libraries(qia_memory_bench PRIVATE qia_topology_memory)
endif()

if(QIA_MEMORY_BUILD_TESTS)
    enable_testing()

    add_executable(test_qubo tests/test_qubo.cpp)
    target_link_libraries(test_qubo PRIVATE qia_topology_memory)
    add_test(NAME test_qubo COMMAND test_qubo)

    add_executable(test_topo tests/test_topo.cpp)
    target_link_libraries(test_topo PRIVATE qia_topology_memory)
    add_test(NAME test_topo COMMAND test_topo)

    add_executable(test_memory_engine tests/test_memory_engine.cpp)
    target_link_libraries(test_memory_engine PRIVATE qia_topology_memory)
    add_test(NAME test_memory_engine COMMAND test_memory_engine)
endif()
