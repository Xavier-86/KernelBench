#include "primitives.cuh"

// Exercise 1/46: 46_Average_Pooling_3D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 27648 ||
        inputs[0].count != 221184) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24, 24]

    // avg_pool3d
    auto* out = static_cast<float*>(output.data);
    parallel_for(27648, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{24, 24, 24}, {12, 12, 12}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}}, true);
    });
}
