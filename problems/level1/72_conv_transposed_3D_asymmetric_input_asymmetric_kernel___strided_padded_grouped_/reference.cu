#include "primitives.cuh"

// Problem 1/72: 72_conv_transposed_3D_asymmetric_input_asymmetric_kernel___strided_padded_grouped_
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 884736 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 1680) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 24, 24]
    auto conv_transpose3d_weight = batch_view<const float>(inputs[1]);  // [8, 2, 3, 5, 7]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(884736, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{12, 24, 24}, {24, 48, 48}, {3, 5, 7}, {2, 2, 2}, {1, 2, 3}, {1, 1, 1}},
                    8, 8, 4, true);
    });
}
