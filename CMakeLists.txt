cmake_minimum_required(VERSION 3.18)
project(cuda_lab LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
find_package(ZLIB REQUIRED)

add_executable(cuda-lab cuda_lab.cpp)
target_compile_features(cuda-lab PRIVATE cxx_std_17)
target_compile_definitions(cuda-lab PRIVATE
    CUDA_LAB_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    CUDA_LAB_NVCC="${CUDAToolkit_NVCC_EXECUTABLE}"
    CUDA_LAB_HOST_COMPILER="${CMAKE_CXX_COMPILER}")
target_include_directories(cuda-lab PRIVATE include)
target_link_libraries(cuda-lab PRIVATE CUDA::cudart ZLIB::ZLIB ${CMAKE_DL_LIBS})
