#include "primitives.cuh"

// Exercise 1/14: 14_Matmul_for_upper_triangular_matrices (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 4096) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [64, 64]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [64, 64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 4096 * sizeof(float), stream) != cudaSuccess) return;

    // mm
    auto* matmul_out = scratch + 0;
    parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64 % 64, col = i % 64;
        int batch = i / 4096;
        float sum = 0;
        for (int j = 0; j < 64; ++j)
            sum += A[batch * 4096 + row * 64 + j * 1]
                 * B[batch * 4096 + j * 64 + col * 1];
        matmul_out[i] = sum;
    });

    // triu
    auto* out = static_cast<float*>(output.data);
    parallel_for(4096, stream, [=] __device__ (int i) {
        out[i] = i / 64 <= i % 64 ? matmul_out[i] : 0.f;
    });
    cudaFreeAsync(scratch, stream);
}
