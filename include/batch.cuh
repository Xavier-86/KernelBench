#pragma once
#include "problem.cuh"

// Each (y,z) slice of the grid runs the same operator on a separate instance.
template<class T>
struct BatchView {
    T* base;
    int64_t stride;

    __device__ operator T*() const {
        const int64_t instance = blockIdx.y + int64_t(gridDim.y) * blockIdx.z;
        return base + instance * stride;
    }
};

template<class T>
BatchView<T> batch_view(const Tensor& tensor) {
    return {static_cast<T*>(tensor.data), tensor.count};
}

template<class Function>
__global__ void batch_map(int count, Function function) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) function(i);
}

struct Batch {
    int instances;

    dim3 grid(int blocks) const {
        // The batch table uses multiples of 32768 above the grid.y limit.
        if (instances <= 65535) return dim3(blocks, instances);
        return dim3(blocks, 32768, instances / 32768);
    }

    template<class Function>
    void parallel_for(int count, cudaStream_t stream, Function function) const {
        const int threads = count <= 32 ? 32 : count <= 128 ? 128 : 256;
        batch_map<<<grid((count + threads - 1) / threads), threads, 0, stream>>>(count, function);
    }
};

struct BatchScratch {
    float* data = nullptr;
    int64_t stride;
    cudaStream_t stream;

    BatchScratch(int64_t elements, Batch batch, cudaStream_t stream)
        : stride(elements), stream(stream) {
        if (cudaMallocAsync(&data, elements * batch.instances * sizeof(float), stream) != cudaSuccess)
            data = nullptr;
    }

    BatchScratch(const BatchScratch&) = delete;
    BatchScratch& operator=(const BatchScratch&) = delete;
    ~BatchScratch() {
        if (data) cudaFreeAsync(data, stream);
    }

    BatchView<float> view(int64_t offset) const { return {data + offset, stride}; }
};
