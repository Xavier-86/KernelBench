#include "primitives.cuh"

// Problem 1/9: 9_Tall_skinny_matrix_multiplication_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4096 ||
        inputs[0].count != 2048 ||
        inputs[1].count != 2048) return;
    auto A = batch_view<const float>(inputs[0]);  // [64, 32]
    auto B = batch_view<const float>(inputs[1]);  // [32, 64]

    // mm
    auto out = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64 % 64, col = i % 64;
        int batch = i / 4096;
        float sum = 0;
        for (int j = 0; j < 32; ++j)
            sum += A[batch * 2048 + row * 32 + j * 1]
                 * B[batch * 2048 + j * 64 + col * 1];
        out[i] = sum;
    });
}
