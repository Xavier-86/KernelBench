#include "primitives.cuh"

// Exercise 2/52: 52_Conv2d_Activation_BatchNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [128, 64, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [128]
    const auto* bn_weight = static_cast<const float*>(inputs[3].data);  // [128]
    const auto* bn_bias = static_cast<const float*>(inputs[4].data);  // [128]
    const auto* bn_running_mean = static_cast<const float*>(inputs[5].data);  // [128]
    const auto* bn_running_var = static_cast<const float*>(inputs[6].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 102400 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // softplus
    auto* softplus_out = scratch + 25600;
    parallel_for(25600, stream, [=] __device__ (int i) {
        softplus_out[i] = softplus(convolution_out[i]);
    });

    // tanh
    auto* tanh_out = scratch + 51200;
    parallel_for(25600, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(softplus_out[i]);
    });

    // mul
    auto* mul_out = scratch + 76800;
    parallel_for(25600, stream, [=] __device__ (int i) {
        mul_out[i] = tanh_out[i] * convolution_out[i];
    });

    // cudnn_batch_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(25600, stream, [=] __device__ (int i) {
        int c = i / 100 % 128;
        out[i] = (mul_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });
    cudaFreeAsync(scratch, stream);
}
