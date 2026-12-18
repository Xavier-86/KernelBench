#include "problem.cuh"

__global__ void output_kernel(const float* A, const float* B, float* out) {
    int64_t instance = blockIdx.x / 64;
    int i = (blockIdx.x % 64) * blockDim.x + threadIdx.x;
    A += instance * 65536;
    B += instance * 1024;
    out += instance * 16384;

    int row = i / 16 % 1024, col = i % 16;
    int batch = i / 16384;
    float sum = 0;
    for (int j = 0; j < 64; ++j)
        sum += A[batch * 65536 + row * 64 + j * 1]
             * B[batch * 1024 + j * 16 + col * 1];
    out[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 16384 ||
        inputs[0].count != 65536 ||
        inputs[1].count != 1024) return;
    const float* A = inputs[0].fp32();  // [16, 64, 64]
    const float* B = inputs[1].fp32();  // [64, 16]

    // mm
    float* out = output.fp32();
    output_kernel<<<64 * instances, 256, 0, stream>>>(A, B, out);
}
