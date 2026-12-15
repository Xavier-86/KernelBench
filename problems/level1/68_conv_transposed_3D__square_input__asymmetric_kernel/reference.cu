#include "primitives.cuh"

// Problem 1/68: 68_conv_transposed_3D__square_input__asymmetric_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 326144 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 4800) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 24, 24, 24]
    auto conv_transpose3d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 3, 5, 5]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(326144, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                    Window{{24, 24, 24}, {26, 28, 28}, {3, 5, 5}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
