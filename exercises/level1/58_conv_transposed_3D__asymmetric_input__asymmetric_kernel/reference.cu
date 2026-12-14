#include "primitives.cuh"

// Exercise 1/58: 58_conv_transposed_3D__asymmetric_input__asymmetric_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 241920 ||
        inputs[0].count != 147456 ||
        inputs[1].count != 6720) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 16, 24, 24]
    const auto* conv_transpose3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 5, 7]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(241920, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{16, 24, 24}, {18, 28, 30}, {3, 5, 7}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
