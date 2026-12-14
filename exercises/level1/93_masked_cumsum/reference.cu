#include "primitives.cuh"

// Exercise 1/93: 93_masked_cumsum (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* mask = static_cast<const bool*>(inputs[1].data);  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 256 * sizeof(float), stream) != cudaSuccess) return;

    // mul
    auto* mul_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = x[i] * mask[i];
    });

    // cumsum
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        float acc = 0;
        for (int j = i - i % 128; j <= i; ++j) acc += mul_out[j];
        out[i] = acc;
    });
    cudaFreeAsync(scratch, stream);
}
