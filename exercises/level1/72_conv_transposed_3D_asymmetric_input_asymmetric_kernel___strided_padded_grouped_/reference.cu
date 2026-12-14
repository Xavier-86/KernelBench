#include "primitives.cuh"

// Exercise 1/72: 72_conv_transposed_3D_asymmetric_input_asymmetric_kernel___strided_padded_grouped_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 884736 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 1680) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 24, 24]
    const auto* conv_transpose3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 2, 3, 5, 7]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(884736, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{12, 24, 24}, {24, 48, 48}, {3, 5, 7}, {2, 2, 2}, {1, 2, 3}, {1, 1, 1}},
                    8, 8, 4, true);
    });
}
