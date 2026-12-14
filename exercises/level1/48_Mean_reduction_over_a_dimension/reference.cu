#include "primitives.cuh"

// Exercise 1/48: 48_Mean_reduction_over_a_dimension (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 66 ||
        inputs[0].count != 2112) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 33]

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(66, stream, [=] __device__ (int i) {
        out[i] = reduce(x + i / 33 * 1056 + i % 33, 32, 33, Reduce::Mean);
    });
}
