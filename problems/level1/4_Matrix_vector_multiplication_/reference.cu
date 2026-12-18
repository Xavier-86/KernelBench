#include "problem.cuh"

__global__ void output_kernel(const float* A, const float* B, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    A += instance * 4096;
    B += instance * 64;
    out += instance * 64;

    int row = i / 1 % 64, col = i % 1;
    int batch = i / 64;
    float sum = 0;
    for (int j = 0; j < 64; ++j)
        sum += A[batch * 4096 + row * 64 + j * 1]
             * B[batch * 64 + j * 1 + col * 1];
    out[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 64 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 64) return;
    const float* A = inputs[0].fp32();  // [64, 64]
    const float* B = inputs[1].fp32();  // [64, 1]

    // mm
    float* out = output.fp32();
    output_kernel<<<instances, 128, 0, stream>>>(A, B, out);
}
