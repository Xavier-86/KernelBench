#include "exercise.cuh"

constexpr int tile = 16;

__global__ void matmul(const float* a, const float* b, float* c, int m, int k, int n) {
    __shared__ float left[tile][tile], right[tile][tile];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * tile + ty;
    int col = blockIdx.x * tile + tx;
    float sum = 0;
    for (int start = 0; start < k; start += tile) {
        // Zero-pad partial tiles so every thread reaches both barriers.
        left[ty][tx] = row < m && start + tx < k ? a[row * k + start + tx] : 0;
        right[ty][tx] = start + ty < k && col < n ? b[(start + ty) * n + col] : 0;
        __syncthreads();
        for (int j = 0; j < tile; ++j) sum += left[ty][j] * right[j][tx];
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    int m = output.shape[0], n = output.shape[1];
    dim3 grid((n + tile - 1) / tile, (m + tile - 1) / tile);
    matmul<<<grid, dim3(tile, tile), 0, stream>>>(
        inputs[0].fp32(), inputs[1].fp32(), output.fp32(), m, inputs[0].shape[1], n);
}
