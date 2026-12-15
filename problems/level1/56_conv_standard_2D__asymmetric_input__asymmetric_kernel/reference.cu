#include "primitives.cuh"

// Problem 1/56: 56_conv_standard_2D__asymmetric_input__asymmetric_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 5760 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 2240) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]
    auto conv2d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 5, 7]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(5760, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 20, 18}, {1, 5, 7}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
}
