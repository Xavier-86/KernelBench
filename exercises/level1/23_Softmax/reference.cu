#include "exercise.cuh"
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

__global__ void softmax(const float* x, float* y, int cols) {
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
    for (int i = lane; i < cols; i += 256) y[i] = expf(x[i] - peak) / total;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    softmax<<<output.shape[0], 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), output.shape[1]);
}
