#include "primitives.cuh"

// Exercise 1/59: 59_conv_standard_3D__asymmetric_input__square_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 77440 ||
        inputs[0].count != 34560 ||
        inputs[1].count != 216) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 24, 24, 10]
    const auto* conv3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 3, 3, 3, 1]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(77440, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv3d_weight, nullptr,
                    Window{{24, 24, 10}, {22, 22, 10}, {3, 3, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 8, 1, false);
    });
}
