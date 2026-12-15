#pragma once
#include "batch.cuh"
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

template<bool logarithmic, class Input>
__global__ void row_softmax(BatchView<Input> input, BatchView<float> output, int cols) {
    const float* x = input;
    float* y = output;
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ Reduce::TempStorage scratch;
    __shared__ float peak, total;
    int lane = threadIdx.x;
    x += int64_t(blockIdx.x) * cols;
    y += int64_t(blockIdx.x) * cols;
    float top = -CUDART_INF_F;
    for (int i = lane; i < cols; i += 256) top = fmaxf(top, x[i]);
    top = Reduce(scratch).Reduce(top, cub::Max());
    if (lane == 0) peak = top;
    __syncthreads();

    float sum = 0;
    for (int i = lane; i < cols; i += 256) sum += expf(x[i] - peak);
    sum = Reduce(scratch).Sum(sum);
    if (lane == 0) total = sum;
    __syncthreads();
    for (int i = lane; i < cols; i += 256) {
        if constexpr (logarithmic) y[i] = (x[i] - peak) - logf(total);
        else y[i] = expf(x[i] - peak) / total;
    }
}
