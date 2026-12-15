#include "primitives.cuh"

// Problem 1/44: 44_Average_Pooling_1D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4128 ||
        inputs[0].count != 4112) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 257]

    // avg_pool2d
    auto out = batch_view<float>(output);
    batch.parallel_for(4128, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{1, 1, 257}, {1, 1, 258}, {1, 1, 8}, {1, 1, 1}, {0, 0, 4}, {1, 1, 1}}, true);
    });
}
