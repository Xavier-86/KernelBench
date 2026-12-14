#include "primitives.cuh"

// Exercise 1/79: 79_conv_transposed_1D_asymmetric_input_square_kernel___padded____strided____dilated__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 8240 ||
        inputs[0].count != 4112 ||
        inputs[1].count != 192) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 257]
    const auto* conv1d_transpose_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(8240, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_transpose_weight, nullptr,
                    Window{{1, 1, 257}, {1, 1, 515}, {1, 1, 3}, {1, 1, 2}, {0, 0, 1}, {1, 1, 2}},
                    8, 8, 1, true);
    });
}
