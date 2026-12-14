#include "exercise.cuh"
#include <cub/block/block_reduce.cuh>

__global__ void layernorm(const float* x, const float* weight, const float* bias,
                          float* y, int cols) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ Reduce::TempStorage scratch;
    __shared__ float mean, scale;
    int lane = threadIdx.x;
    x += int64_t(blockIdx.x) * cols;
    y += int64_t(blockIdx.x) * cols;
    float sum = 0;
    for (int i = lane; i < cols; i += 256) sum += x[i];
    sum = Reduce(scratch).Sum(sum);
    if (lane == 0) mean = sum / cols;
    __syncthreads();

    float variance = 0;
    for (int i = lane; i < cols; i += 256) {
        float delta = x[i] - mean;
        variance += delta * delta;
    }
    variance = Reduce(scratch).Sum(variance);
    if (lane == 0) scale = rsqrtf(variance / cols + 1e-5f);
    __syncthreads();
    for (int i = lane; i < cols; i += 256)
        y[i] = (x[i] - mean) * scale * weight[i] + bias[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    layernorm<<<output.shape[0], 256, 0, stream>>>(
        inputs[0].fp32(), inputs[1].fp32(), inputs[2].fp32(),
        output.fp32(), inputs[1].count);
}
