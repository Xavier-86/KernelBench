#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/27: 27_Conv3d_HardSwish_GroupNorm_Mean
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 32 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 3072 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [16, 3, 4, 4, 4]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [16]
    auto group_norm_weight = batch_view<const float>(inputs[3]);  // [16]
    auto group_norm_bias = batch_view<const float>(inputs[4]);  // [16]
    BatchScratch scratch(69984, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(23328, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {9, 9, 9}, {4, 4, 4}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // hardswish
    auto hardswish_out = scratch.view(23328);
    batch.parallel_for(23328, stream, [=] __device__ (int i) {
        hardswish_out[i] = convolution_out[i] * fminf(1.f, fmaxf(0.f, (convolution_out[i] + 3.f) / 6.f));
    });

    // native_group_norm
    auto group_norm_out = scratch.view(46656);
    group_norm<<<batch.grid(8), 256, 0, stream>>>(
        hardswish_out, group_norm_out, group_norm_weight, group_norm_bias, 2916, 729, 16);

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        out[i] = reduce(group_norm_out + i / 1 * 729 + i % 1, 729, 1, Reduce::Mean);
    });
}
