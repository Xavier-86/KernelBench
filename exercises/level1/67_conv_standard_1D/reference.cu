#include "primitives.cuh"

// Exercise 1/67: 67_conv_standard_1D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4080 ||
        inputs[0].count != 4112 ||
        inputs[1].count != 192) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 257]
    const auto* conv1d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(4080, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_weight, nullptr,
                    Window{{1, 1, 257}, {1, 1, 255}, {1, 1, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
