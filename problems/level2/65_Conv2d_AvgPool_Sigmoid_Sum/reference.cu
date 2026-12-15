#include "primitives.cuh"

// Problem 2/65: 65_Conv2d_AvgPool_Sigmoid_Sum
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(13824, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // avg_pool2d
    auto avg_pool2d_out = scratch.view(12800);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        avg_pool2d_out[i] = pool(i, convolution_out, Window{{1, 10, 10}, {1, 2, 2}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // sigmoid
    auto sigmoid_out = scratch.view(13312);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(avg_pool2d_out[i]);
    });

    // sum
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(sigmoid_out + i / 1 * 256 + i % 1, 256, 1, Reduce::Sum);
    });
}
