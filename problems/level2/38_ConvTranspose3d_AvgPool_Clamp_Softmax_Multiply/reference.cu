#include "row_softmax.cuh"
#include "primitives.cuh"

// Problem 2/38: 38_ConvTranspose3d_AvgPool_Clamp_Softmax_Multiply
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 221184 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 64 ||
        inputs[2].count != 55296 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto scale = batch_view<const float>(inputs[1]);  // [1, 64, 1, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [32, 64, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(677376, batch, stream);
    if (!scratch.data) return;

    // avg_pool3d
    auto avg_pool3d_out = scratch.view(0);
    batch.parallel_for(13824, stream, [=] __device__ (int i) {
        avg_pool3d_out[i] = pool(i, x, Window{{12, 12, 12}, {6, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // convolution
    auto convolution_out = scratch.view(13824);
    batch.parallel_for(221184, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, avg_pool3d_out, conv_transpose_weight, conv_transpose_bias,
                    Window{{6, 6, 6}, {12, 12, 12}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // clamp
    auto clamp_out = scratch.view(235008);
    batch.parallel_for(221184, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(0.0f, convolution_out[i]));
    });

    // _softmax
    auto softmax_out = scratch.view(456192);
    row_softmax<false><<<batch.grid(128), 256, 0, stream>>>(clamp_out, softmax_out, 1728);

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(221184, stream, [=] __device__ (int i) {
        out[i] = softmax_out[i] * scale[i / 1728 % 64];
    });
}
