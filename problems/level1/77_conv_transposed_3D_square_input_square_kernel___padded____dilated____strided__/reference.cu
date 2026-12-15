#include "primitives.cuh"

// Problem 1/77: 77_conv_transposed_3D_square_input_square_kernel___padded____dilated____strided__
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1267728 ||
        inputs[0].count != 147456 ||
        inputs[1].count != 1728) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 16, 24, 24]
    auto conv_transpose3d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 3, 3, 3]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(1267728, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{16, 24, 24}, {33, 49, 49}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}},
                    8, 8, 1, true);
    });
}
