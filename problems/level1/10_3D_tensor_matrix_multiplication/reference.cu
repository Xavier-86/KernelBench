#include "primitives.cuh"

// Problem 1/10: 10_3D_tensor_matrix_multiplication
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 16384 ||
        inputs[0].count != 65536 ||
        inputs[1].count != 1024) return;
    auto A = batch_view<const float>(inputs[0]);  // [16, 64, 64]
    auto B = batch_view<const float>(inputs[1]);  // [64, 16]

    // mm
    auto out = batch_view<float>(output);
    batch.parallel_for(16384, stream, [=] __device__ (int i) {
        int row = i / 16 % 1024, col = i % 16;
        int batch = i / 16384;
        float sum = 0;
        for (int j = 0; j < 64; ++j)
            sum += A[batch * 65536 + row * 64 + j * 1]
                 * B[batch * 1024 + j * 16 + col * 1];
        out[i] = sum;
    });
}
