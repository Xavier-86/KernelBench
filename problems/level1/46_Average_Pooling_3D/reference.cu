#include "primitives.cuh"

// Problem 1/46: 46_Average_Pooling_3D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 27648 ||
        inputs[0].count != 221184) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24, 24]

    // avg_pool3d
    auto out = batch_view<float>(output);
    batch.parallel_for(27648, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{24, 24, 24}, {12, 12, 12}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}}, true);
    });
}
