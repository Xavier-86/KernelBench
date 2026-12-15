#include "primitives.cuh"

// Problem 1/50: 50_conv_standard_2D__square_input__square_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 580800 ||
        inputs[0].count != 301056 ||
        inputs[1].count != 34848 ||
        inputs[2].count != 96) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 224, 224]
    auto conv1_weight = batch_view<const float>(inputs[1]);  // [96, 3, 11, 11]
    auto conv1_bias = batch_view<const float>(inputs[2]);  // [96]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(580800, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1_weight, conv1_bias,
                    Window{{1, 224, 224}, {1, 55, 55}, {1, 11, 11}, {1, 4, 4}, {0, 2, 2}, {1, 1, 1}},
                    3, 96, 1, false);
    });
}
