#include "primitives.cuh"

// Exercise 1/75: 75_conv_transposed_2D_asymmetric_input_asymmetric_kernel_strided__grouped____padded____dilated__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 54880 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 240) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv_transpose2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 2, 3, 5]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(54880, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 49, 70}, {1, 3, 5}, {1, 2, 3}, {0, 1, 2}, {1, 2, 1}},
                    8, 8, 4, true);
    });
}
