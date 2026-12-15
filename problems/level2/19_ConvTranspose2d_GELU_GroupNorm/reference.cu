#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/19: 19_ConvTranspose2d_GELU_GroupNorm
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 25088 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 36864 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 64, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [64]
    auto group_norm_weight = batch_view<const float>(inputs[3]);  // [64]
    auto group_norm_bias = batch_view<const float>(inputs[4]);  // [64]
    BatchScratch scratch(50176, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(25088, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 14, 14}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // gelu
    auto gelu_out = scratch.view(25088);
    batch.parallel_for(25088, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(convolution_out[i]);
    });

    // native_group_norm
    auto out = batch_view<float>(output);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(
        gelu_out, out, group_norm_weight, group_norm_bias, 1568, 196, 64);
}
