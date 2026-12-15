#include "primitives.cuh"

// Problem 2/43: 43_Conv3d_Max_LogSumExp_ReLU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 432 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 32, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(249264, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(221184, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {12, 12, 12}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, false);
    });

    // max_pool3d_with_indices
    auto max_pool3d_out = scratch.view(221184);
    batch.parallel_for(27648, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, convolution_out, Window{{12, 12, 12}, {6, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // logsumexp
    auto logsumexp_out = scratch.view(248832);
    batch.parallel_for(432, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(max_pool3d_out + i / 216 * 13824 + i % 216, 64, 216, Reduce::LogSumExp);
    });

    // relu
    auto out = batch_view<float>(output);
    batch.parallel_for(432, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, logsumexp_out[i]);
    });
}
