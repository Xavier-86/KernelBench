#include "primitives.cuh"

// Exercise 1/73: 73_conv_transposed_3D_asymmetric_input_square_kernel__strided_padded__grouped (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1661168 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1728) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24, 24]
    const auto* conv_transpose3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 3, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(1661168, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{24, 24, 24}, {47, 47, 47}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
