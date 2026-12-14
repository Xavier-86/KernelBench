#include "primitives.cuh"

// Exercise 1/3: 3_Batched_matrix_multiplication (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 3072 ||
        inputs[0].count != 2048 ||
        inputs[1].count != 3072) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [2, 32, 32]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [2, 32, 48]

    // bmm
    auto* out = static_cast<float*>(output.data);
    parallel_for(3072, stream, [=] __device__ (int i) {
        int row = i / 48 % 32, col = i % 48;
        int batch = i / 1536;
        float sum = 0;
        for (int j = 0; j < 32; ++j)
            sum += A[batch * 1024 + row * 32 + j * 1]
                 * B[batch * 1536 + j * 48 + col * 1];
        out[i] = sum;
    });
}
