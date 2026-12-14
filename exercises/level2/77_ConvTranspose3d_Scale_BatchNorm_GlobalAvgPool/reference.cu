#include "primitives.cuh"

// Exercise 2/77: 77_ConvTranspose3d_Scale_BatchNorm_GlobalAvgPool (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1024000 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 128, 5, 5, 5]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [128]
    const auto* batch_norm_weight = static_cast<const float*>(inputs[3].data);  // [128]
    const auto* batch_norm_bias = static_cast<const float*>(inputs[4].data);  // [128]
    const auto* batch_norm_running_mean = static_cast<const float*>(inputs[5].data);  // [128]
    const auto* batch_norm_running_var = static_cast<const float*>(inputs[6].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 3145728 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(1048576, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {16, 16, 16}, {5, 5, 5}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // mul
    auto* mul_out = scratch + 1048576;
    parallel_for(1048576, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * 2.0f;
    });

    // cudnn_batch_norm
    auto* batch_norm_out = scratch + 2097152;
    parallel_for(1048576, stream, [=] __device__ (int i) {
        int c = i / 4096 % 128;
        batch_norm_out[i] = (mul_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = reduce(batch_norm_out + i / 1 * 4096 + i % 1, 4096, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
