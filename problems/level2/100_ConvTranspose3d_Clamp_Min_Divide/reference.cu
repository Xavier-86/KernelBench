#include "primitives.cuh"

// Problem 2/100: 100_ConvTranspose3d_Clamp_Min_Divide
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 3114752 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 221184 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 128, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(6229504, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(3114752, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // clamp
    auto clamp_out = scratch.view(3114752);
    batch.parallel_for(3114752, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(3e+38f, fmaxf(-1.0f, convolution_out[i]));
    });

    // div
    auto out = batch_view<float>(output);
    batch.parallel_for(3114752, stream, [=] __device__ (int i) {
        out[i] = clamp_out[i] / 2.0f;
    });
}
