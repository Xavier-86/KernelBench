#include "primitives.cuh"

// Exercise 1/60: 60_conv_standard_3D__square_input__asymmetric_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 126720 ||
        inputs[0].count != 82944 ||
        inputs[1].count != 2520) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 24, 24, 24]
    const auto* conv3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 3, 3, 5, 7]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(126720, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv3d_weight, nullptr,
                    Window{{24, 24, 24}, {22, 20, 18}, {3, 5, 7}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 8, 1, false);
    });
}
