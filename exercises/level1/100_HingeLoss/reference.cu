#include "primitives.cuh"

// Exercise 1/100: 100_HingeLoss (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1 ||
        inputs[0].count != 4 ||
        inputs[1].count != 2) return;
    const auto* predictions = static_cast<const float*>(inputs[0].data);  // [2, 2]
    const auto* targets = static_cast<const float*>(inputs[1].data);  // [2]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 12 * sizeof(float), stream) != cudaSuccess) return;

    // mul
    auto* mul_out = scratch + 0;
    parallel_for(4, stream, [=] __device__ (int i) {
        mul_out[i] = predictions[i] * targets[i / 1 % 2];
    });

    // rsub
    auto* rsub_out = scratch + 4;
    parallel_for(4, stream, [=] __device__ (int i) {
        rsub_out[i] = 1.0f - mul_out[i];
    });

    // clamp
    auto* clamp_out = scratch + 8;
    parallel_for(4, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(3e+38f, fmaxf(0.0f, rsub_out[i]));
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = reduce(clamp_out + i / 1 * 4 + i % 1, 4, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
