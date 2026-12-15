#include "primitives.cuh"

// Problem 2/2: 2_ConvTranspose2d_BiasAdd_Clamp_Scaling_Clamp_Divide
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 73728 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 36864 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [64, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [64, 64, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(368640, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // add
    auto add_out = scratch.view(73728);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + bias[i / 576 % 64];
    });

    // clamp
    auto clamp_out = scratch.view(147456);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(0.0f, add_out[i]));
    });

    // mul
    auto mul_out = scratch.view(221184);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        mul_out[i] = clamp_out[i] * 2.0f;
    });

    // clamp
    auto clamp_out_2 = scratch.view(294912);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        clamp_out_2[i] = fminf(1.0f, fmaxf(0.0f, mul_out[i]));
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        out[i] = clamp_out_2[i] / 2.0f;
    });
}
