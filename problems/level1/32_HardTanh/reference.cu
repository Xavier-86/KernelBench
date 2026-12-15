#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const float* x = inputs[0].fp32();
    float* out = output.fp32();
    parallel_for(output.count, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(-1.0f, x[i]));
    });
}
