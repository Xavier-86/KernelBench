#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/83: 83_Conv3d_GroupNorm_Min_Clamp_Dropout
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 32000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [16, 3, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [16]
    auto norm_weight = batch_view<const float>(inputs[3]);  // [16]
    auto norm_bias = batch_view<const float>(inputs[4]);  // [16]
    BatchScratch scratch(96000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // native_group_norm
    auto group_norm_out = scratch.view(32000);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(
        convolution_out, group_norm_out, norm_weight, norm_bias, 2000, 1000, 16);

    // minimum
    auto minimum_out = scratch.view(64000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(group_norm_out[i], 0.0f);
    });

    // clamp
    auto out = batch_view<float>(output);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(0.0f, minimum_out[i]));
    });
}
