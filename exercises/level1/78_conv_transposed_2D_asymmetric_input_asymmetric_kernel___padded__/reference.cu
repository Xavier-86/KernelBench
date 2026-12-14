#include "primitives.cuh"

// Exercise 1/78: 78_conv_transposed_2D_asymmetric_input_asymmetric_kernel___padded__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 9216 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 1344) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv_transpose2d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 7]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(9216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 3, 7}, {1, 1, 1}, {0, 1, 3}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
