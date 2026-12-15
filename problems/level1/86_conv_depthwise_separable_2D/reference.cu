#include "primitives.cuh"

// Problem 1/86: 86_conv_depthwise_separable_2D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 9216 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 72 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]
    auto depthwise_weight = batch_view<const float>(inputs[1]);  // [8, 1, 3, 3]
    auto pointwise_weight = batch_view<const float>(inputs[2]);  // [8, 8, 1, 1]
    BatchScratch scratch(9216, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(9216, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, depthwise_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                    8, 8, 8, false);
    });

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(9216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, convolution_out, pointwise_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
