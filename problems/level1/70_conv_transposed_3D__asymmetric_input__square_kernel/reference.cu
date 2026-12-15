#include "primitives.cuh"

// Problem 1/70: 70_conv_transposed_3D__asymmetric_input__square_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 281216 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1728) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24, 24]
    auto conv_transpose3d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 3, 3, 3]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(281216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{24, 24, 24}, {26, 26, 26}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
