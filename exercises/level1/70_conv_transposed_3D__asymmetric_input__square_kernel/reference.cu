#include "primitives.cuh"

// Exercise 1/70: 70_conv_transposed_3D__asymmetric_input__square_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 281216 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1728) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24, 24]
    const auto* conv_transpose3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 3, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(281216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{24, 24, 24}, {26, 26, 26}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
