#include "primitives.cuh"

// Problem 2/78: 78_ConvTranspose3d_Max_Max_Sum
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 54 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 256000 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [32, 64, 5, 5, 5]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(1731200, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(1557376, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // max_pool3d_with_indices
    auto max_pool3d_out = scratch.view(1557376);
    batch.parallel_for(170368, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, convolution_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // max_pool3d_with_indices
    auto max_pool3d_out_2 = scratch.view(1727744);
    batch.parallel_for(3456, stream, [=] __device__ (int i) {
        max_pool3d_out_2[i] = pool(i, max_pool3d_out, Window{{11, 11, 11}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // sum
    auto out = batch_view<float>(output);
    batch.parallel_for(54, stream, [=] __device__ (int i) {
        out[i] = reduce(max_pool3d_out_2 + i / 27 * 1728 + i % 27, 64, 27, Reduce::Sum);
    });
}
