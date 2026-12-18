#include "problem.cuh"

__global__ void hard_tanh(const float* x, float* out, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i];
    out[i] = fminf(1.0f, fmaxf(-1.0f, v));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    int64_t count = output.count * output.instances;
    if (count == 0) return;
    hard_tanh<<<(count + 255) / 256, 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), count);
}
