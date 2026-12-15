#include "primitives.cuh"

// Problem 1/98: 98_KLDivLoss
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    auto predictions = batch_view<const float>(inputs[0]);  // [2, 128]
    auto targets = batch_view<const float>(inputs[1]);  // [2, 128]
    BatchScratch scratch(1025, batch, stream);
    if (!scratch.data) return;

    // log
    auto log_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        log_out[i] = logf(predictions[i]);
    });

    // mul
    auto mul_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = targets[i] * log_out[i];
    });

    // xlogy
    auto xlogy_out = scratch.view(512);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        xlogy_out[i] = targets[i] * logf(targets[i]);
    });

    // sub
    auto sub_out = scratch.view(768);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        sub_out[i] = xlogy_out[i] - mul_out[i];
    });

    // sum
    auto sum_out = scratch.view(1024);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(sub_out + i / 1 * 256 + i % 1, 256, 1, Reduce::Sum);
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = sum_out[i] / 2.0f;
    });
}
