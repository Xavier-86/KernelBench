#include "primitives.cuh"

// Problem 1/93: 93_masked_cumsum
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto mask = batch_view<const bool>(inputs[1]);  // [2, 128]
    BatchScratch scratch(256, batch, stream);
    if (!scratch.data) return;

    // mul
    auto mul_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = x[i] * mask[i];
    });

    // cumsum
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        float acc = 0;
        for (int j = i - i % 128; j <= i; ++j) acc += mul_out[j];
        out[i] = acc;
    });
}
