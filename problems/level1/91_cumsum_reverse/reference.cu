#include "primitives.cuh"

// Problem 1/91: 91_cumsum_reverse
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 256) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    BatchScratch scratch(512, batch, stream);
    if (!scratch.data) return;

    // flip
    auto flip_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        flip_out[i] = x[i / 128 * 128 + 127 - i % 128];
    });

    // cumsum
    auto cumsum_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        float acc = 0;
        for (int j = i - i % 128; j <= i; ++j) acc += flip_out[j];
        cumsum_out[i] = acc;
    });

    // flip
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = cumsum_out[i / 128 * 128 + 127 - i % 128];
    });
}
