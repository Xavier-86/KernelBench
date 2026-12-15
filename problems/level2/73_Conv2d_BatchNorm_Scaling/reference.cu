#include "primitives.cuh"

// Problem 2/73: 73_Conv2d_BatchNorm_Scaling
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 12800 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64 ||
        inputs[5].count != 64 ||
        inputs[6].count != 64 ||
        inputs[7].count != 1) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    auto bn_weight = batch_view<const float>(inputs[3]);  // [64]
    auto bn_bias = batch_view<const float>(inputs[4]);  // [64]
    auto bn_running_mean = batch_view<const float>(inputs[5]);  // [64]
    auto bn_running_var = batch_view<const float>(inputs[6]);  // [64]
    BatchScratch scratch(25600, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // cudnn_batch_norm
    auto batch_norm_out = scratch.view(12800);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        int c = i / 100 % 64;
        batch_norm_out[i] = (convolution_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = batch_norm_out[i] * 2.0f;
    });
}
