#include "problem.cuh"

__global__ void selu(const float* x, float* out, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i];
    out[i] = 1.0507009873554805f * (v > 0 ? v : 1.6732632423543772f * expm1f(v));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    int64_t count = output.count * output.instances;
    if (count == 0) return;
    selu<<<(count + 255) / 256, 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), count);
}
