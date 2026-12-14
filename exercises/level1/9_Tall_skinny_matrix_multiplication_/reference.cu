#include "primitives.cuh"

// Exercise 1/9: 9_Tall_skinny_matrix_multiplication_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4096 ||
        inputs[0].count != 2048 ||
        inputs[1].count != 2048) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [64, 32]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [32, 64]

    // mm
    auto* out = static_cast<float*>(output.data);
    parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64 % 64, col = i % 64;
        int batch = i / 4096;
        float sum = 0;
        for (int j = 0; j < 32; ++j)
            sum += A[batch * 2048 + row * 32 + j * 1]
                 * B[batch * 2048 + j * 64 + col * 1];
        out[i] = sum;
    });
}
