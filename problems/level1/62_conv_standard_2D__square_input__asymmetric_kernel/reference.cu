#include "primitives.cuh"

// Problem 1/62: 62_conv_standard_2D__square_input__asymmetric_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 5120 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 2880) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]
    auto conv2d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 5, 9]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(5120, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 20, 16}, {1, 5, 9}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
