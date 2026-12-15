#include "channel_softmax.cuh"

// Problem 2/91: 91_ConvTranspose2d_Softmax_BiasAdd_Scaling_Sigmoid
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 160000 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [128, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [64, 128, 4, 4]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [128]
    BatchScratch scratch(640000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(160000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 25, 25}, {1, 4, 4}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // _softmax
    auto softmax_out = scratch.view(160000);
    channel_softmax(batch, convolution_out, softmax_out, 2, 128, 625, stream);

    // add
    auto add_out = scratch.view(320000);
    batch.parallel_for(160000, stream, [=] __device__ (int i) {
        add_out[i] = softmax_out[i] + bias[i / 625 % 128];
    });

    // mul
    auto mul_out = scratch.view(480000);
    batch.parallel_for(160000, stream, [=] __device__ (int i) {
        mul_out[i] = add_out[i] * 2.0f;
    });

    // sigmoid
    auto out = batch_view<float>(output);
    batch.parallel_for(160000, stream, [=] __device__ (int i) {
        out[i] = sigmoid(mul_out[i]);
    });
}
