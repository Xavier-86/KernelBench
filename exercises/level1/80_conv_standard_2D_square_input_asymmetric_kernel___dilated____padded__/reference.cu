#include "primitives.cuh"

// Exercise 1/80: 80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2560 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 2880) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 5, 9]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(2560, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 20, 8}, {1, 5, 9}, {1, 1, 1}, {0, 2, 4}, {1, 2, 3}},
                    8, 8, 1, false);
    });
}
