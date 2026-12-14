#include "primitives.cuh"

// Exercise 1/55: 55_conv_standard_2D__asymmetric_input__square_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 7744 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 576) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(7744, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 22, 22}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
