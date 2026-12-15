#include "primitives.cuh"

// Problem 1/37: 37_FrobeniusNorm_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 32, 33]
    BatchScratch scratch(1, batch, stream);
    if (!scratch.data) return;

    // linalg_vector_norm
    auto linalg_vector_norm_out = scratch.view(0);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        linalg_vector_norm_out[i] = reduce(x + i / 1 * 33792 + i % 1, 33792, 1, Reduce::Norm);
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(33792, stream, [=] __device__ (int i) {
        out[i] = x[i] / linalg_vector_norm_out[0];
    });
}
