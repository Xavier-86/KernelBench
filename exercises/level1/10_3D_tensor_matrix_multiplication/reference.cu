#include "primitives.cuh"

// Exercise 1/10: 10_3D_tensor_matrix_multiplication (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 16384 ||
        inputs[0].count != 65536 ||
        inputs[1].count != 1024) return;
    const auto* A = static_cast<const float*>(inputs[0].data);  // [16, 64, 64]
    const auto* B = static_cast<const float*>(inputs[1].data);  // [64, 16]

    // mm
    auto* out = static_cast<float*>(output.data);
    parallel_for(16384, stream, [=] __device__ (int i) {
        int row = i / 16 % 1024, col = i % 16;
        int batch = i / 16384;
        float sum = 0;
        for (int j = 0; j < 64; ++j)
            sum += A[batch * 65536 + row * 64 + j * 1]
                 * B[batch * 1024 + j * 16 + col * 1];
        out[i] = sum;
    });
}
