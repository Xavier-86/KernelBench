#include "primitives.cuh"

// Problem 1/100: 100_HingeLoss
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1 ||
        inputs[0].count != 4 ||
        inputs[1].count != 2) return;
    auto predictions = batch_view<const float>(inputs[0]);  // [2, 2]
    auto targets = batch_view<const float>(inputs[1]);  // [2]
    BatchScratch scratch(12, batch, stream);
    if (!scratch.data) return;

    // mul
    auto mul_out = scratch.view(0);
    batch.parallel_for(4, stream, [=] __device__ (int i) {
        mul_out[i] = predictions[i] * targets[i / 1 % 2];
    });

    // rsub
    auto rsub_out = scratch.view(4);
    batch.parallel_for(4, stream, [=] __device__ (int i) {
        rsub_out[i] = 1.0f - mul_out[i];
    });

    // clamp
    auto clamp_out = scratch.view(8);
    batch.parallel_for(4, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(3e+38f, fmaxf(0.0f, rsub_out[i]));
    });

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = reduce(clamp_out + i / 1 * 4 + i % 1, 4, 1, Reduce::Mean);
    });
}
