#include "problem.cuh"

// Reduce eight warps. Only thread 0 uses the final result.
__device__ float block_reduce(float v) {
    __shared__ float partial[8];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffff, v, offset);
        v = v + other;
    }
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < 8 ? partial[lane] : 0.f;
        for (int offset = 4; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xffffffff, v, offset);
            v = v + other;
        }
    }
    return v;
}

__global__ void layernorm(const float* x, const float* weight, const float* bias,
                          float* y, int cols) {
    __shared__ float mean, scale;
    int lane = threadIdx.x;
    x += int64_t(blockIdx.x) * cols;
    y += int64_t(blockIdx.x) * cols;
    float sum = 0;
    for (int i = lane; i < cols; i += 256) sum += x[i];
    sum = block_reduce(sum);
    if (lane == 0) mean = sum / cols;
    __syncthreads();

    float variance = 0;
    for (int i = lane; i < cols; i += 256) {
        float delta = x[i] - mean;
        variance += delta * delta;
    }
    variance = block_reduce(variance);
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
