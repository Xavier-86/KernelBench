#include "primitives.cuh"

// Problem 2/44: 44_ConvTranspose2d_Multiply_GlobalAvgPool_GlobalAvgPool_Mean
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 128, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(295168, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(147456, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // mul
    auto mul_out = scratch.view(147456);
    batch.parallel_for(147456, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * 0.5f;
    });

    // mean
    auto mean_out = scratch.view(294912);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(mul_out + i / 1 * 576 + i % 1, 576, 1, Reduce::Mean);
    });

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = reduce(mean_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Mean);
    });
}
