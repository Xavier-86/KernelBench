#include "primitives.cuh"

// Problem 1/14: 14_Matmul_for_upper_triangular_matrices
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 4096) return;
    auto A = batch_view<const float>(inputs[0]);  // [64, 64]
    auto B = batch_view<const float>(inputs[1]);  // [64, 64]
    BatchScratch scratch(4096, batch, stream);
    if (!scratch.data) return;

    // mm
    auto matmul_out = scratch.view(0);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64 % 64, col = i % 64;
        int batch = i / 4096;
        float sum = 0;
        for (int j = 0; j < 64; ++j)
            sum += A[batch * 4096 + row * 64 + j * 1]
                 * B[batch * 4096 + j * 64 + col * 1];
        matmul_out[i] = sum;
    });

    // triu
    auto out = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        out[i] = i / 64 <= i % 64 ? matmul_out[i] : 0.f;
    });
}
