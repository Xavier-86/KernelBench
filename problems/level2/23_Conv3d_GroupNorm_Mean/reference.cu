#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/23: 23_Conv3d_GroupNorm_Mean
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1944 ||
        inputs[2].count != 24 ||
        inputs[3].count != 24 ||
        inputs[4].count != 24) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [24, 3, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [24]
    auto group_norm_weight = batch_view<const float>(inputs[3]);  // [24]
    auto group_norm_bias = batch_view<const float>(inputs[4]);  // [24]
    BatchScratch scratch(96000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(48000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 24, 1, false);
    });

    // native_group_norm
    auto group_norm_out = scratch.view(48000);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(
        convolution_out, group_norm_out, group_norm_weight, group_norm_bias, 3000, 1000, 24);

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(group_norm_out + i / 1 * 24000 + i % 1, 24000, 1, Reduce::Mean);
    });
}
