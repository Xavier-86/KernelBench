#include "channel_softmax.cuh"

// Problem 2/89: 89_ConvTranspose3d_MaxPool_Softmax_Subtract_Swish_Max
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 3456 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto subtract = batch_view<const float>(inputs[1]);  // [16]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [3, 16, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [16]
    BatchScratch scratch(718848, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(442368, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // max_pool3d_with_indices
    auto max_pool3d_out = scratch.view(442368);
    batch.parallel_for(55296, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, convolution_out, Window{{24, 24, 24}, {12, 12, 12}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // _softmax
    auto softmax_out = scratch.view(497664);
    channel_softmax(batch, max_pool3d_out, softmax_out, 2, 16, 1728, stream);

    // sub
    auto sub_out = scratch.view(552960);
    batch.parallel_for(55296, stream, [=] __device__ (int i) {
        sub_out[i] = softmax_out[i] - subtract[i / 1728 % 16];
    });

    // sigmoid
    auto sigmoid_out = scratch.view(608256);
    batch.parallel_for(55296, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(sub_out[i]);
    });

    // mul
    auto mul_out = scratch.view(663552);
    batch.parallel_for(55296, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * sub_out[i];
    });

    // max
    auto out = batch_view<float>(output);
    batch.parallel_for(3456, stream, [=] __device__ (int i) {
        out[i] = reduce(mul_out + i / 1728 * 27648 + i % 1728, 16, 1728, Reduce::Max);
    });
}
