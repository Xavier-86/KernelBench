#include "problem.cuh"

__global__ void output_kernel(const float* A, const float* s, float* out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    A += instance * 4096;
    s += instance * 1;
    out += instance * 4096;

    out[i] = A[i] * s[0];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 1) return;
    const float* A = inputs[0].fp32();  // [64, 64]
    const float* s = inputs[1].fp32();  // []

    // mul
    float* out = output.fp32();
    output_kernel<<<16 * instances, 256, 0, stream>>>(A, s, out);
}
