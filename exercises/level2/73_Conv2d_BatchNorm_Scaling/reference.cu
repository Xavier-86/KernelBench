#include "primitives.cuh"

// Exercise 2/73: 73_Conv2d_BatchNorm_Scaling (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 12800 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64 ||
        inputs[5].count != 64 ||
        inputs[6].count != 64 ||
        inputs[7].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    const auto* bn_weight = static_cast<const float*>(inputs[3].data);  // [64]
    const auto* bn_bias = static_cast<const float*>(inputs[4].data);  // [64]
    const auto* bn_running_mean = static_cast<const float*>(inputs[5].data);  // [64]
    const auto* bn_running_var = static_cast<const float*>(inputs[6].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 25600 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // cudnn_batch_norm
    auto* batch_norm_out = scratch + 12800;
    parallel_for(12800, stream, [=] __device__ (int i) {
        int c = i / 100 % 64;
        batch_norm_out[i] = (convolution_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = batch_norm_out[i] * 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
