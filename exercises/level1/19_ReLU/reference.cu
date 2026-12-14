#include "exercise.cuh"

__global__ void relu(const float* x, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] <= 0.f ? 0.f : x[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count == 0) return;
    relu<<<(output.count + 255) / 256, 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), output.count);
}
