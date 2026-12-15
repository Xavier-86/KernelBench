#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/85: 85_Conv2d_GroupNorm_Scale_MaxPool_Clamp
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 512 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 64 ||
        inputs[2].count != 4608 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64 ||
        inputs[5].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto scale = batch_view<const float>(inputs[1]);  // [64, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [64, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [64]
    auto group_norm_weight = batch_view<const float>(inputs[4]);  // [64]
    auto group_norm_bias = batch_view<const float>(inputs[5]);  // [64]
    BatchScratch scratch(38912, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // native_group_norm
    auto group_norm_out = scratch.view(12800);
    group_norm<<<batch.grid(32), 256, 0, stream>>>(
        convolution_out, group_norm_out, group_norm_weight, group_norm_bias, 400, 100, 64);

    // mul
    auto mul_out = scratch.view(25600);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        mul_out[i] = group_norm_out[i] * scale[i / 100 % 64];
    });

    // max_pool2d_with_indices
    auto max_pool2d_out = scratch.view(38400);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, mul_out, Window{{1, 10, 10}, {1, 2, 2}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // clamp
    auto out = batch_view<float>(output);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(0.0f, max_pool2d_out[i]));
    });
}
