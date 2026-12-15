#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Descriptors are on the host. Data points to contiguous row-major device memory.
struct Tensor {
    void* data;
    int64_t count;
    int64_t shape[8];
    // count and shape describe one instance. Consecutive instances have stride count.
    int instances = 1;
    float* fp32() const { return static_cast<float*>(data); }
};

extern "C" void solve(const Tensor* inputs, Tensor output, cudaStream_t stream);
