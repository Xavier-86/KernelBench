#include "primitives.cuh"

// Problem 1/83: 83_conv_depthwise_2D_square_input_asymmetric_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 8448 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 24) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]
    auto conv2d_weight = batch_view<const float>(inputs[1]);  // [8, 1, 3, 1]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(8448, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 22, 24}, {1, 3, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 8, false);
    });
}
