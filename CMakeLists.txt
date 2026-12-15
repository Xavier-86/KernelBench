cmake_minimum_required(VERSION 3.18)
project(KernelForge LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

add_executable(kernelforge kernelforge.cpp)
target_compile_features(kernelforge PRIVATE cxx_std_17)
target_compile_definitions(kernelforge PRIVATE
    KERNELFORGE_BUILD="${CMAKE_CURRENT_BINARY_DIR}"
    KERNELFORGE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    KERNELFORGE_NVCC="${CUDAToolkit_NVCC_EXECUTABLE}"
    KERNELFORGE_HOST_COMPILER="${CMAKE_CXX_COMPILER}")
target_include_directories(kernelforge PRIVATE include)
target_link_libraries(kernelforge PRIVATE CUDA::cudart ZLIB::ZLIB Threads::Threads ${CMAKE_DL_LIBS})
