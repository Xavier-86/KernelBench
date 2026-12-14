#include "primitives.cuh"

// Exercise 1/87: 87_conv_pointwise_2D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 9216 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* conv1d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 1, 1]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(9216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
