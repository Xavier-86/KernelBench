#include "primitives.cuh"

// Problem 2/15: 15_ConvTranspose3d_BatchNorm_Subtract
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 778688 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 13824 ||
        inputs[2].count != 32 ||
        inputs[3].count != 32 ||
        inputs[4].count != 32 ||
        inputs[5].count != 32 ||
        inputs[6].count != 32 ||
        inputs[7].count != 1) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [16, 32, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [32]
    auto batch_norm_weight = batch_view<const float>(inputs[3]);  // [32]
    auto batch_norm_bias = batch_view<const float>(inputs[4]);  // [32]
    auto batch_norm_running_mean = batch_view<const float>(inputs[5]);  // [32]
    auto batch_norm_running_var = batch_view<const float>(inputs[6]);  // [32]
    BatchScratch scratch(1557440, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(778688, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    16, 32, 1, true);
    });

    // cudnn_batch_norm
    auto batch_norm_out = scratch.view(778688);
    batch.parallel_for(778688, stream, [=] __device__ (int i) {
        int c = i / 12167 % 32;
        batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // mean
    auto mean_out = scratch.view(1557376);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(batch_norm_out + i / 1 * 12167 + i % 1, 12167, 1, Reduce::Mean);
    });

    // sub
    auto out = batch_view<float>(output);
    batch.parallel_for(778688, stream, [=] __device__ (int i) {
        out[i] = batch_norm_out[i] - mean_out[i / 12167 % 64];
    });
}
