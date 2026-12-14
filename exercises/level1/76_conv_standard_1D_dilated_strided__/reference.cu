#include "primitives.cuh"

// Exercise 1/76: 76_conv_standard_1D_dilated_strided__ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1328 ||
        inputs[0].count != 4112 ||
        inputs[1].count != 192) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 257]
    const auto* conv1d_weight = static_cast<const float*>(inputs[1].data);  // [8, 8, 3]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(1328, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_weight, nullptr,
                    Window{{1, 1, 257}, {1, 1, 83}, {1, 1, 3}, {1, 1, 3}, {0, 0, 0}, {1, 1, 4}},
                    8, 8, 1, false);
    });
}
