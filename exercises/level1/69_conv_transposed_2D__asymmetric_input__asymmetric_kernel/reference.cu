#include "primitives.cuh"

// Exercise 1/69: 69_conv_transposed_2D__asymmetric_input__asymmetric_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 11648 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 960) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv_transpose2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 5]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(11648, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 26, 28}, {1, 3, 5}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
