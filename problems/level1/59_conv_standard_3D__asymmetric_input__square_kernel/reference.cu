#include "primitives.cuh"

// Problem 1/59: 59_conv_standard_3D__asymmetric_input__square_kernel
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 77440 ||
        inputs[0].count != 34560 ||
        inputs[1].count != 216) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 24, 24, 10]
    auto conv3d_weight = batch_view<const float>(inputs[1]);  // [8, 3, 3, 3, 1]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(77440, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv3d_weight, nullptr,
                    Window{{24, 24, 10}, {22, 22, 10}, {3, 3, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 8, 1, false);
    });
}
