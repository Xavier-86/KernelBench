#include "primitives.cuh"

// Problem 1/38: 38_L1Norm_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 257]
    BatchScratch scratch(516, batch, stream);
    if (!scratch.data) return;

    // abs
    auto abs_out = scratch.view(0);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        abs_out[i] = fabsf(x[i]);
    });

    // mean
    auto mean_out = scratch.view(514);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(abs_out + i / 1 * 257 + i % 1, 257, 1, Reduce::Mean);
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] / mean_out[i / 257 % 2];
    });
}
