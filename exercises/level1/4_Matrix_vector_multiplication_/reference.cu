#include "primitives.cuh"

// Exercise 1/4: 4_Matrix_vector_multiplication_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 64 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 64) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [64, 64]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [64, 1]

    // mm
    auto* out = static_cast<float*>(output.data);
    parallel_for(64, stream, [=] __device__ (int i) {
        int row = i / 1 % 64, col = i % 1;
        int batch = i / 64;
        float sum = 0;
        for (int j = 0; j < 64; ++j)
            sum += A[batch * 4096 + row * 64 + j * 1]
                 * B[batch * 64 + j * 1 + col * 1];
        out[i] = sum;
    });
}
