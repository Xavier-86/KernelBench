#include "primitives.cuh"

// Problem 1/94: 94_MSELoss
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    auto predictions = batch_view<const float>(inputs[0]);  // [2, 128]
    auto targets = batch_view<const float>(inputs[1]);  // [2, 128]
    BatchScratch scratch(512, batch, stream);
    if (!scratch.data) return;

    // sub
    auto sub_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        sub_out[i] = predictions[i] - targets[i];
    });

    // pow
    auto pow_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        pow_out[i] = powf(sub_out[i], 2.0f);
    });

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = reduce(pow_out + i / 1 * 256 + i % 1, 256, 1, Reduce::Mean);
    });
}
