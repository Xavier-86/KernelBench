#include "primitives.cuh"

// Exercise 2/11: 11_ConvTranspose2d_BatchNorm_Tanh_MaxPool_GroupNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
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
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 128, 5, 5]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [128]
    const auto* batch_norm_weight = static_cast<const float*>(inputs[3].data);  // [128]
    const auto* batch_norm_bias = static_cast<const float*>(inputs[4].data);  // [128]
    const auto* batch_norm_running_mean = static_cast<const float*>(inputs[5].data);  // [128]
    const auto* batch_norm_running_var = static_cast<const float*>(inputs[6].data);  // [128]
    const auto* group_norm_weight = static_cast<const float*>(inputs[8].data);  // [128]
    const auto* group_norm_bias = static_cast<const float*>(inputs[9].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 163072 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(50176, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 14, 14}, {1, 5, 5}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // cudnn_batch_norm
    auto* batch_norm_out = scratch + 50176;
    parallel_for(50176, stream, [=] __device__ (int i) {
        int c = i / 196 % 128;
        batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // tanh
    auto* tanh_out = scratch + 100352;
    parallel_for(50176, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(batch_norm_out[i]);
    });

    // max_pool2d_with_indices
    auto* max_pool2d_out = scratch + 150528;
    parallel_for(12544, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, tanh_out, Window{{1, 14, 14}, {1, 7, 7}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // native_group_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(12544, stream, [=] __device__ (int i) {
        out[i] = normalize(max_pool2d_out + i / 784 * 784, 784, i % 784, 1e-05f) * group_norm_weight[i / 49 % 128] + group_norm_bias[i / 49 % 128];
    });
    cudaFreeAsync(scratch, stream);
}
