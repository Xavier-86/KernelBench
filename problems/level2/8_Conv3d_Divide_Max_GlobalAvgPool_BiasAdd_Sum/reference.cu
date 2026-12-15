#include "primitives.cuh"

// Problem 2/8: 8_Conv3d_Divide_Max_GlobalAvgPool_BiasAdd_Sum
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 16 ||
        inputs[2].count != 3456 ||
        inputs[3].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [16, 1, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [16, 8, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [16]
    BatchScratch scratch(68064, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 16, 1, false);
    });

    // div
    auto div_out = scratch.view(32000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        div_out[i] = convolution_out[i] / 2.0f;
    });

    // max_pool3d_with_indices
    auto max_pool3d_out = scratch.view(64000);
    batch.parallel_for(4000, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, div_out, Window{{10, 10, 10}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // mean
    auto mean_out = scratch.view(68000);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(max_pool3d_out + i / 1 * 125 + i % 1, 125, 1, Reduce::Mean);
    });

    // add
    auto add_out = scratch.view(68032);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        add_out[i] = mean_out[i] + bias[i / 1 % 16];
    });

    // sum
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(add_out + i / 1 * 16 + i % 1, 16, 1, Reduce::Sum);
    });
}
