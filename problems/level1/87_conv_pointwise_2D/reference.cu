#include "primitives.cuh"

// Problem 1/87: 87_conv_pointwise_2D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 9216 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]
    auto conv1d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 1, 1]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(9216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
