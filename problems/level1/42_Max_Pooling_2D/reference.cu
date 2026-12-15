#include "primitives.cuh"

// Problem 1/42: 42_Max_Pooling_2D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 8464 ||
        inputs[0].count != 9216) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]

    // max_pool2d_with_indices
    auto out = batch_view<float>(output);
    batch.parallel_for(8464, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{1, 24, 24}, {1, 23, 23}, {1, 4, 4}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}}, false);
    });
}
