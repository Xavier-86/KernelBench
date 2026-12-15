#include "channel_softmax.cuh"

// Problem 2/6: 6_Conv3d_Softmax_MaxPool_MaxPool
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [16, 3, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [16]
    BatchScratch scratch(68000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // _softmax
    auto softmax_out = scratch.view(32000);
    channel_softmax(batch, convolution_out, softmax_out, 2, 16, 1000, stream);

    // max_pool3d_with_indices
    auto max_pool3d_out = scratch.view(64000);
    batch.parallel_for(4000, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, softmax_out, Window{{10, 10, 10}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // max_pool3d_with_indices
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = pool(i, max_pool3d_out, Window{{5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });
}
