#include "primitives.cuh"

// Problem 1/41: 41_Max_Pooling_1D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1632 ||
        inputs[0].count != 2048) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 64]

    // max_pool2d_with_indices
    auto out = batch_view<float>(output);
    batch.parallel_for(1632, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{1, 1, 64}, {1, 1, 51}, {1, 1, 8}, {1, 1, 1}, {0, 0, 4}, {1, 1, 3}}, false);
    });
}
