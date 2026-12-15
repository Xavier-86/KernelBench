#include "primitives.cuh"

// Problem 1/18: 18_Matmul_with_transposed_both
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 4096) return;
    auto A = batch_view<const float>(inputs[0]);  // [64, 64]
    auto B = batch_view<const float>(inputs[1]);  // [64, 64]

    // mm
    auto out = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64 % 64, col = i % 64;
        int batch = i / 4096;
        float sum = 0;
        for (int j = 0; j < 64; ++j)
            sum += A[batch * 4096 + row * 1 + j * 64]
                 * B[batch * 4096 + j * 1 + col * 64];
        out[i] = sum;
    });
}
