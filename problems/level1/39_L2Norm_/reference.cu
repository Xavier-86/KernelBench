#include "primitives.cuh"

// Problem 1/39: 39_L2Norm_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 257]
    BatchScratch scratch(2, batch, stream);
    if (!scratch.data) return;

    // linalg_vector_norm
    auto linalg_vector_norm_out = scratch.view(0);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        linalg_vector_norm_out[i] = reduce(x + i / 1 * 257 + i % 1, 257, 1, Reduce::Norm);
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] / linalg_vector_norm_out[i / 257 % 2];
    });
}
