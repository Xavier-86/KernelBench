#include "exercise.cuh"

__global__ void sigmoid(const float* x, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.f / (1.f + expf(-x[i]));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count == 0) return;
    sigmoid<<<(output.count + 255) / 256, 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), output.count);
}
