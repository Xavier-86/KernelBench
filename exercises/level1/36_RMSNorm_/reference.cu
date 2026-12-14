#include "primitives.cuh"

// Exercise 1/36: 36_RMSNorm_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 32, 33]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 40128 * sizeof(float), stream) != cudaSuccess) return;

    // pow
    auto* pow_out = scratch + 0;
    parallel_for(33792, stream, [=] __device__ (int i) {
        pow_out[i] = powf(x[i], 2.0f);
    });

    // mean
    auto* mean_out = scratch + 33792;
    parallel_for(2112, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(pow_out + i / 1056 * 16896 + i % 1056, 16, 1056, Reduce::Mean);
    });

    // add
    auto* add_out = scratch + 35904;
    parallel_for(2112, stream, [=] __device__ (int i) {
        add_out[i] = mean_out[i] + 1e-05f;
    });

    // sqrt
    auto* sqrt_out = scratch + 38016;
    parallel_for(2112, stream, [=] __device__ (int i) {
        sqrt_out[i] = sqrtf(add_out[i]);
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(33792, stream, [=] __device__ (int i) {
        out[i] = x[i] / sqrt_out[i / 16896 * 1056 + i % 1056];
    });
    cudaFreeAsync(scratch, stream);
}
