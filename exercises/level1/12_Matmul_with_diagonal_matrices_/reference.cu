#include "primitives.cuh"

// Exercise 1/12: 12_Matmul_with_diagonal_matrices_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4096 ||
        inputs[0].count != 64 ||
        inputs[1].count != 4096) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [64]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [64, 64]

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(4096, stream, [=] __device__ (int i) {
        out[i] = A[i / 64 % 64] * B[i];
    });
}
