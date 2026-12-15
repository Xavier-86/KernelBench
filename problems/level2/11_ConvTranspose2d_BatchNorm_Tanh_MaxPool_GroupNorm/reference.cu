#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/11: 11_ConvTranspose2d_BatchNorm_Tanh_MaxPool_GroupNorm
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 12544 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 204800 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1 ||
        inputs[8].count != 128 ||
        inputs[9].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 128, 5, 5]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [128]
    auto batch_norm_weight = batch_view<const float>(inputs[3]);  // [128]
    auto batch_norm_bias = batch_view<const float>(inputs[4]);  // [128]
    auto batch_norm_running_mean = batch_view<const float>(inputs[5]);  // [128]
    auto batch_norm_running_var = batch_view<const float>(inputs[6]);  // [128]
    auto group_norm_weight = batch_view<const float>(inputs[8]);  // [128]
    auto group_norm_bias = batch_view<const float>(inputs[9]);  // [128]
    BatchScratch scratch(163072, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(50176, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 14, 14}, {1, 5, 5}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // cudnn_batch_norm
    auto batch_norm_out = scratch.view(50176);
    batch.parallel_for(50176, stream, [=] __device__ (int i) {
        int c = i / 196 % 128;
        batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // tanh
    auto tanh_out = scratch.view(100352);
    batch.parallel_for(50176, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(batch_norm_out[i]);
    });

    // max_pool2d_with_indices
    auto max_pool2d_out = scratch.view(150528);
    batch.parallel_for(12544, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, tanh_out, Window{{1, 14, 14}, {1, 7, 7}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // native_group_norm
    auto out = batch_view<float>(output);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(
        max_pool2d_out, out, group_norm_weight, group_norm_bias, 784, 49, 128);
}
