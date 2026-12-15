#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/79: 79_Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto multiplier = batch_view<const float>(inputs[1]);  // [16, 1, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [16, 3, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [16]
    BatchScratch scratch(160000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // mul
    auto mul_out = scratch.view(32000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * multiplier[i / 1000 % 16];
    });

    // native_batch_norm
    auto batch_norm_out = scratch.view(64000);
    group_norm<<<batch.grid(32), 256, 0, stream>>>(
        mul_out, batch_norm_out, {}, {}, 1000, 1, 1);

    // clamp
    auto clamp_out = scratch.view(96000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, batch_norm_out[i]));
    });

    // mul
    auto mul_out_2 = scratch.view(128000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out_2[i] = clamp_out[i] * multiplier[i / 1000 % 16];
    });

    // max
    auto out = batch_view<float>(output);
    batch.parallel_for(2000, stream, [=] __device__ (int i) {
        out[i] = reduce(mul_out_2 + i / 1000 * 16000 + i % 1000, 16, 1000, Reduce::Max);
    });
}
