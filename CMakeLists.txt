cmake_minimum_required(VERSION 3.14)
project(PlatEMO_CPP CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
    Eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
    GIT_PROGRESS TRUE
)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(Eigen)

# ── snn-simulator static library (only the files needed for integration) ──────
set(SNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../snn-simulator")

add_library(snn_libs STATIC
    ${SNN_ROOT}/src/core/neuron.cpp
    ${SNN_ROOT}/src/core/network.cpp
    ${SNN_ROOT}/src/encoding/encoder.cpp
    ${SNN_ROOT}/src/encoding/rateEncoder.cpp
    ${SNN_ROOT}/src/encoding/poissonEncoder.cpp
    ${SNN_ROOT}/src/encoding/ttfsEncoder.cpp
    ${SNN_ROOT}/src/decoding/classificationDecoder.cpp
    ${SNN_ROOT}/src/core/simulator.cpp
)
target_include_directories(snn_libs PUBLIC ${SNN_ROOT}/include)
target_compile_options(snn_libs PRIVATE -O2 -Wall)

find_package(OpenMP REQUIRED)

# ─────────────────────────────────────────────────────────────────────────────
add_executable(platemo_cpp src/main.cpp)
target_include_directories(platemo_cpp PRIVATE include ${SNN_ROOT}/include)
target_link_libraries(platemo_cpp PRIVATE Eigen3::Eigen snn_libs OpenMP::OpenMP_CXX)
target_compile_options(platemo_cpp PRIVATE -O2 -Wall)
target_compile_definitions(platemo_cpp PRIVATE LIF_WORKER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/lif/lif_worker.py")

add_executable(moea_overhead_bench tools/moea_overhead_bench.cpp)
target_include_directories(moea_overhead_bench PRIVATE include ${SNN_ROOT}/include)
target_link_libraries(moea_overhead_bench PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX)
target_compile_options(moea_overhead_bench PRIVATE -O2 -Wall)

add_executable(smop_bench tools/smop_bench.cpp)
target_include_directories(smop_bench PRIVATE include)
target_link_libraries(smop_bench PRIVATE Eigen3::Eigen)
target_compile_options(smop_bench PRIVATE -O2 -Wall)

add_executable(reevaluar_frente tools/reevaluar_frente.cpp)
target_include_directories(reevaluar_frente PRIVATE include ${SNN_ROOT}/include)
target_link_libraries(reevaluar_frente PRIVATE Eigen3::Eigen snn_libs OpenMP::OpenMP_CXX)
target_compile_options(reevaluar_frente PRIVATE -O2 -Wall)
add_executable(reevaluar_guardado tools/reevaluar_guardado.cpp)
target_include_directories(reevaluar_guardado PRIVATE include ${SNN_ROOT}/include)
target_link_libraries(reevaluar_guardado PRIVATE Eigen3::Eigen snn_libs OpenMP::OpenMP_CXX)
target_compile_options(reevaluar_guardado PRIVATE -O2 -Wall)
add_executable(confusion_guardado tools/confusion_guardado.cpp)
target_include_directories(confusion_guardado PRIVATE include ${SNN_ROOT}/include)
target_link_libraries(confusion_guardado PRIVATE Eigen3::Eigen snn_libs OpenMP::OpenMP_CXX)
target_compile_options(confusion_guardado PRIVATE -O2 -Wall)
