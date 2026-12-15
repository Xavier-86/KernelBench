#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/60: 60_ConvTranspose3d_Swish_GroupNorm_HardSwish
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 389344 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [3, 16, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [16]
    auto group_norm_weight = batch_view<const float>(inputs[3]);  // [16]
    auto group_norm_bias = batch_view<const float>(inputs[4]);  // [16]
    BatchScratch scratch(1557376, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // sigmoid
    auto sigmoid_out = scratch.view(389344);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(convolution_out[i]);
    });

    // mul
    auto mul_out = scratch.view(778688);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * convolution_out[i];
    });

    // native_group_norm
    auto group_norm_out = scratch.view(1168032);
    group_norm<<<batch.grid(8), 256, 0, stream>>>(mul_out, group_norm_out, group_norm_weight, group_norm_bias, 48668, 12167, 16);

    // hardswish
    auto out = batch_view<float>(output);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        out[i] = group_norm_out[i] * fminf(1.f, fmaxf(0.f, (group_norm_out[i] + 3.f) / 6.f));
    });
}
