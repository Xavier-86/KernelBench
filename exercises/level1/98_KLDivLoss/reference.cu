#include "primitives.cuh"

// Exercise 1/98: 98_KLDivLoss (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const auto* predictions = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* targets = static_cast<const float*>(inputs[1].data);  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1025 * sizeof(float), stream) != cudaSuccess) return;

    // log
    auto* log_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        log_out[i] = logf(predictions[i]);
    });

    // mul
    auto* mul_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = targets[i] * log_out[i];
    });

    // xlogy
    auto* xlogy_out = scratch + 512;
    parallel_for(256, stream, [=] __device__ (int i) {
        xlogy_out[i] = targets[i] * logf(targets[i]);
    });

    // sub
    auto* sub_out = scratch + 768;
    parallel_for(256, stream, [=] __device__ (int i) {
        sub_out[i] = xlogy_out[i] - mul_out[i];
    });

    // sum
    auto* sum_out = scratch + 1024;
    parallel_for(1, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(sub_out + i / 1 * 256 + i % 1, 256, 1, Reduce::Sum);
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = sum_out[i] / 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
