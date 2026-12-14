#include "primitives.cuh"

// Exercise 1/11: 11_4D_tensor_matrix_multiplication (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4096 ||
        inputs[0].count != 1024 ||
        inputs[1].count != 256) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [2, 8, 8, 8]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [8, 32]

    // einsum
    auto* out = static_cast<float*>(output.data);
    parallel_for(4096, stream, [=] __device__ (int i) {
        float sum = 0;
        for (int j = 0; j < 8; ++j) sum += A[i / 32 * 8 + j] * B[j * 32 + i % 32];
        out[i] = sum;
    });
}
