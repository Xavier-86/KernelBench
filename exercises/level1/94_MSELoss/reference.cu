#include "primitives.cuh"

// Exercise 1/94: 94_MSELoss (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const auto* predictions = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* targets = static_cast<const float*>(inputs[1].data);  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 512 * sizeof(float), stream) != cudaSuccess) return;

    // sub
    auto* sub_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        sub_out[i] = predictions[i] - targets[i];
    });

    // pow
    auto* pow_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        pow_out[i] = powf(sub_out[i], 2.0f);
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = reduce(pow_out + i / 1 * 256 + i % 1, 256, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
