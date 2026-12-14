#include "primitives.cuh"

// Exercise 1/42: 42_Max_Pooling_2D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 8464 ||
        inputs[0].count != 9216) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]

    // max_pool2d_with_indices
    auto* out = static_cast<float*>(output.data);
    parallel_for(8464, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{1, 24, 24}, {1, 23, 23}, {1, 4, 4}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}}, false);
    });
}
