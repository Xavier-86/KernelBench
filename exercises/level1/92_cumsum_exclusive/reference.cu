#include "primitives.cuh"

// Exercise 1/92: 92_cumsum_exclusive (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 256) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]

    // exclusive_sum
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        float sum = 0;
        for (int j = i - i % 128; j < i; ++j) sum += x[j];
        out[i] = sum;
    });
}
