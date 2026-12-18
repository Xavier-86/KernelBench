#include "problem.cuh"

__global__ void output_kernel(const float* A, const float* B, float* out) {
    int64_t instance = blockIdx.x / 12;
    int i = (blockIdx.x % 12) * blockDim.x + threadIdx.x;
    A += instance * 2048;
    B += instance * 3072;
    out += instance * 3072;

    int row = i / 48 % 32, col = i % 48;
    int batch = i / 1536;
    float sum = 0;
    for (int j = 0; j < 32; ++j)
        sum += A[batch * 1024 + row * 32 + j * 1]
             * B[batch * 1536 + j * 48 + col * 1];
    out[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 3072 ||
        inputs[0].count != 2048 ||
        inputs[1].count != 3072) return;
    const float* A = inputs[0].fp32();  // [2, 32, 32]
    const float* B = inputs[1].fp32();  // [2, 32, 48]

    // bmm
    float* out = output.fp32();
    output_kernel<<<12 * instances, 256, 0, stream>>>(A, B, out);
}
