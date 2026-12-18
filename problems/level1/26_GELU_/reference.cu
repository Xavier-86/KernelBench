#include "problem.cuh"

__global__ void gelu_kernel(const float* x, float* out, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i];
    out[i] = 0.5f * v * (1.f + erff(v * 0.70710678f));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    int64_t count = output.count * output.instances;
    if (count == 0) return;
    gelu_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), count);
}
