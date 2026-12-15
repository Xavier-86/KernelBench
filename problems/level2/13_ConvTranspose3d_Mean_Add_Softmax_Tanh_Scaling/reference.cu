#include "channel_softmax.cuh"

// Problem 2/13: 13_ConvTranspose3d_Mean_Add_Softmax_Tanh_Scaling
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 18432 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 64 ||
        inputs[2].count != 27648 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 12, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [1, 64, 1, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [16, 64, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(294912, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(221184, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {12, 12, 12}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
                    16, 64, 1, true);
    });

    // mean
    auto mean_out = scratch.view(221184);
    batch.parallel_for(18432, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(convolution_out + i / 144 * 1728 + i % 144, 12, 144, Reduce::Mean);
    });

    // add
    auto add_out = scratch.view(239616);
    batch.parallel_for(18432, stream, [=] __device__ (int i) {
        add_out[i] = mean_out[i] + bias[i / 144 % 64];
    });

    // _softmax
    auto softmax_out = scratch.view(258048);
    channel_softmax(batch, add_out, softmax_out, 2, 64, 144, stream);

    // tanh
    auto tanh_out = scratch.view(276480);
    batch.parallel_for(18432, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(softmax_out[i]);
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(18432, stream, [=] __device__ (int i) {
        out[i] = tanh_out[i] * 2.0f;
    });
}
