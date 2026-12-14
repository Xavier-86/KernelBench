#include "primitives.cuh"

// Exercise 1/66: 66_conv_standard_3D__asymmetric_input__asymmetric_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 80640 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 2520) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 16, 24, 24]
    const auto* conv3d_weight = static_cast<const float*>(inputs[1].data);  // [8, 3, 3, 5, 7]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(80640, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv3d_weight, nullptr,
                    Window{{16, 24, 24}, {14, 20, 18}, {3, 5, 7}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 8, 1, false);
    });
}
