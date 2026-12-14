#include "primitives.cuh"

// Exercise 1/38: 38_L1Norm_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 516 * sizeof(float), stream) != cudaSuccess) return;

    // abs
    auto* abs_out = scratch + 0;
    parallel_for(514, stream, [=] __device__ (int i) {
        abs_out[i] = fabsf(x[i]);
    });

    // mean
    auto* mean_out = scratch + 514;
    parallel_for(2, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(abs_out + i / 1 * 257 + i % 1, 257, 1, Reduce::Mean);
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] / mean_out[i / 257 % 2];
    });
    cudaFreeAsync(scratch, stream);
}
