#include "primitives.cuh"

// Problem 1/11: 11_4D_tensor_matrix_multiplication
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4096 ||
        inputs[0].count != 1024 ||
        inputs[1].count != 256) return;
    auto A = batch_view<const float>(inputs[0]);  // [2, 8, 8, 8]
    auto B = batch_view<const float>(inputs[1]);  // [8, 32]

    // einsum
    auto out = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        float sum = 0;
        for (int j = 0; j < 8; ++j) sum += A[i / 32 * 8 + j] * B[j * 32 + i % 32];
        out[i] = sum;
    });
}
