#include "primitives.cuh"

// Exercise 1/43: 43_Max_Pooling_3D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 20160 ||
        inputs[0].count != 270336) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 32, 33, 16]

    // max_pool3d_with_indices
    auto* out = static_cast<float*>(output.data);
    parallel_for(20160, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{32, 33, 16}, {14, 15, 6}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {3, 3, 3}}, false);
    });
}
