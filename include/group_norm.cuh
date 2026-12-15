#pragma once
#include "batch.cuh"
#include <cub/block/block_reduce.cuh>

// Use one block per group to compute the mean and variance once.
template<class Input>
__global__ void group_norm(BatchView<Input> x, BatchView<float> y,
                           BatchView<const float> weight, BatchView<const float> bias,
                           int group_size, int spatial_size, int channels) {
    using Block = cub::BlockReduce<float, 256>;
    __shared__ Block::TempStorage scratch;
    __shared__ float mean, inv_std;
    int base = blockIdx.x * group_size;
    float sum = 0;
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) sum += x[base + j];
    sum = Block(scratch).Sum(sum);
    if (threadIdx.x == 0) mean = sum / group_size;
    __syncthreads();

    float squares = 0;
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        float delta = x[base + j] - mean;
        squares += delta * delta;
    }
    squares = Block(scratch).Sum(squares);
    if (threadIdx.x == 0) inv_std = rsqrtf(squares / group_size + 1e-5f);
    __syncthreads();
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        int i = base + j;
        int c = i / spatial_size % channels;
        float normalized = (x[i] - mean) * inv_std;
        y[i] = weight.base ? normalized * weight[c] + bias[c] : normalized;
    }
}
