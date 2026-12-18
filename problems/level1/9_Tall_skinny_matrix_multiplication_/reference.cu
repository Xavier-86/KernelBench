#include "problem.cuh"

__global__ void output_kernel(const float* A, const float* B, float* out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    A += instance * 2048;
    B += instance * 2048;
    out += instance * 4096;

    int row = i / 64 % 64, col = i % 64;
    int batch = i / 4096;
    float sum = 0;
    for (int j = 0; j < 32; ++j)
        sum += A[batch * 2048 + row * 32 + j * 1]
             * B[batch * 2048 + j * 64 + col * 1];
    out[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4096 ||
        inputs[0].count != 2048 ||
        inputs[1].count != 2048) return;
    const float* A = inputs[0].fp32();  // [64, 32]
    const float* B = inputs[1].fp32();  // [32, 64]

    // mm
    float* out = output.fp32();
    output_kernel<<<16 * instances, 256, 0, stream>>>(A, B, out);
}
