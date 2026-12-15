#include "primitives.cuh"

// Problem 1/5: 5_Matrix_scalar_multiplication
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4096 ||
        inputs[0].count != 4096 ||
        inputs[1].count != 1) return;
    auto A = batch_view<const float>(inputs[0]);  // [64, 64]
    auto s = batch_view<const float>(inputs[1]);  // []

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        out[i] = A[i] * s[0];
    });
}
