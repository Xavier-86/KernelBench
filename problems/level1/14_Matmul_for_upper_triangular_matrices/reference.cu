#include "problem.cuh"

__global__ void matmul_kernel(const float* A, const float* B, float* matmul_out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    A += instance * 4096;
    B += instance * 4096;
    matmul_out += instance * 4096;

    int row = i / 64 % 64, col = i % 64;
    int batch = i / 4096;
    float sum = 0;
    for (int j = 0; j < 64; ++j)
        sum += A[batch * 4096 + row * 64 + j * 1]
             * B[batch * 4096 + j * 64 + col * 1];
    matmul_out[i] = sum;
}

__global__ void output_kernel(const float* matmul_out, float* out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    matmul_out += instance * 4096;
    out += instance * 4096;

    out[i] = i / 64 <= i % 64 ? matmul_out[i] : 0.f;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 4096) return;
    const float* A = inputs[0].fp32();  // [64, 64]
    const float* B = inputs[1].fp32();  // [64, 64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 4096 * instances, stream) != cudaSuccess)
        return;

    // mm
    float* matmul_out = scratch;
    matmul_kernel<<<16 * instances, 256, 0, stream>>>(A, B, matmul_out);

    // triu
    float* out = output.fp32();
    output_kernel<<<16 * instances, 256, 0, stream>>>(matmul_out, out);
    cudaFreeAsync(scratch, stream);
}
