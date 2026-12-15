#include "primitives.cuh"

// Problem 2/50: 50_ConvTranspose3d_Scaling_AvgPool_BiasAdd_Scaling
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 42592 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1 ||
        inputs[2].count != 16 ||
        inputs[3].count != 1 ||
        inputs[4].count != 1296 ||
        inputs[5].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto scale1 = batch_view<const float>(inputs[1]);  // []
    auto bias = batch_view<const float>(inputs[2]);  // [16, 1, 1, 1]
    auto scale2 = batch_view<const float>(inputs[3]);  // []
    auto conv_transpose_weight = batch_view<const float>(inputs[4]);  // [3, 16, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[5]);  // [16]
    BatchScratch scratch(863872, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // mul
    auto mul_out = scratch.view(389344);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * scale1[0];
    });

    // avg_pool3d
    auto avg_pool3d_out = scratch.view(778688);
    batch.parallel_for(42592, stream, [=] __device__ (int i) {
        avg_pool3d_out[i] = pool(i, mul_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // add
    auto add_out = scratch.view(821280);
    batch.parallel_for(42592, stream, [=] __device__ (int i) {
        add_out[i] = avg_pool3d_out[i] + bias[i / 1331 % 16];
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(42592, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * scale2[0];
    });
}
