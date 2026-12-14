#include "primitives.cuh"

// Exercise 1/50: 50_conv_standard_2D__square_input__square_kernel (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 580800 ||
        inputs[0].count != 301056 ||
        inputs[1].count != 34848 ||
        inputs[2].count != 96) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 224, 224]
    const auto* conv1_weight = static_cast<const float*>(inputs[1].data);  // [96, 3, 11, 11]
    const auto* conv1_bias = static_cast<const float*>(inputs[2].data);  // [96]

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(580800, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1_weight, conv1_bias,
                    Window{{1, 224, 224}, {1, 55, 55}, {1, 11, 11}, {1, 4, 4}, {0, 2, 2}, {1, 1, 1}},
                    3, 96, 1, false);
    });
}
