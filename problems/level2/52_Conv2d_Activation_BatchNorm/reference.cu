#include "primitives.cuh"

// Problem 2/52: 52_Conv2d_Activation_BatchNorm
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [128, 64, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [128]
    auto bn_weight = batch_view<const float>(inputs[3]);  // [128]
    auto bn_bias = batch_view<const float>(inputs[4]);  // [128]
    auto bn_running_mean = batch_view<const float>(inputs[5]);  // [128]
    auto bn_running_var = batch_view<const float>(inputs[6]);  // [128]
    BatchScratch scratch(102400, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // softplus
    auto softplus_out = scratch.view(25600);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        softplus_out[i] = softplus(convolution_out[i]);
    });

    // tanh
    auto tanh_out = scratch.view(51200);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(softplus_out[i]);
    });

    // mul
    auto mul_out = scratch.view(76800);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        mul_out[i] = tanh_out[i] * convolution_out[i];
    });

    // cudnn_batch_norm
    auto out = batch_view<float>(output);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        int c = i / 100 % 128;
        out[i] = (mul_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });
}
