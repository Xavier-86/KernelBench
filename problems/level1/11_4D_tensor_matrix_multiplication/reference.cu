#include "problem.cuh"

__global__ void output_kernel(const float* A, const float* B, float* out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    A += instance * 1024;
    B += instance * 256;
    out += instance * 4096;

    float sum = 0;
    for (int j = 0; j < 8; ++j) sum += A[i / 32 * 8 + j] * B[j * 32 + i % 32];
    out[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4096 ||
        inputs[0].count != 1024 ||
        inputs[1].count != 256) return;
    const float* A = inputs[0].fp32();  // [2, 8, 8, 8]
    const float* B = inputs[1].fp32();  // [8, 32]

    // einsum
    float* out = output.fp32();
    output_kernel<<<16 * instances, 256, 0, stream>>>(A, B, out);
}
