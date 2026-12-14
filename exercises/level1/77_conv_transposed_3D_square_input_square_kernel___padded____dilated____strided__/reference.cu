#include "primitives.cuh"

// Exercise 1/77: 77_conv_transposed_3D_square_input_square_kernel___padded____dilated____strided__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1267728 ||
        inputs[0].count != 147456 ||
        inputs[1].count != 1728) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 16, 24, 24]
    const auto* conv_transpose3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3, 3, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(1267728, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{16, 24, 24}, {33, 49, 49}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}},
                    8, 8, 1, true);
    });
}
