#include "channel_softmax.cuh"

// Problem 2/49: 49_ConvTranspose3d_Softmax_Sigmoid
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [32, 64, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(3538944, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // _softmax
    auto softmax_out = scratch.view(1769472);
    channel_softmax(batch, convolution_out, softmax_out, 2, 64, 13824, stream);

    // sigmoid
    auto out = batch_view<float>(output);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        out[i] = sigmoid(softmax_out[i]);
    });
}
