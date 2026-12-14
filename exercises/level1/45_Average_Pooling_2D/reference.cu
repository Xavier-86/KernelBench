#include "primitives.cuh"

// Exercise 1/45: 45_Average_Pooling_2D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 64 ||
        inputs[0].count != 9216) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]

    // avg_pool2d
    auto* out = static_cast<float*>(output.data);
    parallel_for(64, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{1, 24, 24}, {1, 2, 2}, {1, 11, 11}, {1, 11, 11}, {0, 0, 0}, {1, 1, 1}}, true);
    });
}
