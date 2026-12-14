#include "primitives.cuh"

// Exercise 1/91: 91_cumsum_reverse (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 256) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 512 * sizeof(float), stream) != cudaSuccess) return;

    // flip
    auto* flip_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        flip_out[i] = x[i / 128 * 128 + 127 - i % 128];
    });

    // cumsum
    auto* cumsum_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        float acc = 0;
        for (int j = i - i % 128; j <= i; ++j) acc += flip_out[j];
        cumsum_out[i] = acc;
    });

    // flip
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = cumsum_out[i / 128 * 128 + 127 - i % 128];
    });
    cudaFreeAsync(scratch, stream);
}
