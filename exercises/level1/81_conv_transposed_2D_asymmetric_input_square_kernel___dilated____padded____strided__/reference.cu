#include "primitives.cuh"

// Exercise 1/81: 81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 222784 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 576) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv_transpose2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(222784, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 118, 118}, {1, 3, 3}, {1, 5, 5}, {0, 1, 1}, {1, 2, 2}},
                    8, 8, 1, true);
    });
}
