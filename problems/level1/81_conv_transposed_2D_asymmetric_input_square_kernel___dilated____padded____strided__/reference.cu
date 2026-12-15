#include "primitives.cuh"

// Problem 1/81: 81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 222784 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 576) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24]
    auto conv_transpose2d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 3, 3]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(222784, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose2d_weight, nullptr,
                    Window{{1, 24, 24}, {1, 118, 118}, {1, 3, 3}, {1, 5, 5}, {0, 1, 1}, {1, 2, 2}},
                    8, 8, 1, true);
    });
}
