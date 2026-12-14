#include "primitives.cuh"

// Exercise 1/5: 5_Matrix_scalar_multiplication (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 1) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [64, 64]
    const auto* s = static_cast<const float*>(inputs[1].data);  // []

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(4096, stream, [=] __device__ (int i) {
        out[i] = A[i] * s[0];
    });
}
