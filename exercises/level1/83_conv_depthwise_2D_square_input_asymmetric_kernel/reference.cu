#include "primitives.cuh"

// Exercise 1/83: 83_conv_depthwise_2D_square_input_asymmetric_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 8448 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 24) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 1, 3, 1]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(8448, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 22, 24}, {1, 3, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 8, false);
    });
}
