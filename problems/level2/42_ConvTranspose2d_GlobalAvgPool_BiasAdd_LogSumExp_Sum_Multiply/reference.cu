#include "primitives.cuh"

// Problem 2/42: 42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [128, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [64, 128, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [128]
    BatchScratch scratch(50692, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(50176, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 14, 14}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // mean
    auto mean_out = scratch.view(50176);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(convolution_out + i / 1 * 196 + i % 1, 196, 1, Reduce::Mean);
    });

    // add
    auto add_out = scratch.view(50432);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        add_out[i] = mean_out[i] + bias[i / 1 % 128];
    });

    // logsumexp
    auto logsumexp_out = scratch.view(50688);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(add_out + i / 1 * 128 + i % 1, 128, 1, Reduce::LogSumExp);
    });

    // sum
    auto sum_out = scratch.view(50690);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(logsumexp_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Sum);
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = sum_out[i] * 10.0f;
    });
}
