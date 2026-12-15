#include "primitives.cuh"

// Problem 2/77: 77_ConvTranspose3d_Scale_BatchNorm_GlobalAvgPool
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1024000 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 128, 5, 5, 5]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [128]
    auto batch_norm_weight = batch_view<const float>(inputs[3]);  // [128]
    auto batch_norm_bias = batch_view<const float>(inputs[4]);  // [128]
    auto batch_norm_running_mean = batch_view<const float>(inputs[5]);  // [128]
    auto batch_norm_running_var = batch_view<const float>(inputs[6]);  // [128]
    BatchScratch scratch(3145728, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(1048576, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {16, 16, 16}, {5, 5, 5}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // mul
    auto mul_out = scratch.view(1048576);
    batch.parallel_for(1048576, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * 2.0f;
    });

    // cudnn_batch_norm
    auto batch_norm_out = scratch.view(2097152);
    batch.parallel_for(1048576, stream, [=] __device__ (int i) {
        int c = i / 4096 % 128;
        batch_norm_out[i] = (mul_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // mean
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = reduce(batch_norm_out + i / 1 * 4096 + i % 1, 4096, 1, Reduce::Mean);
    });
}
