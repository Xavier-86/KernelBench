#include "primitives.cuh"

// Exercise 2/15: 15_ConvTranspose3d_BatchNorm_Subtract (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 778688 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 13824 ||
        inputs[2].count != 32 ||
        inputs[3].count != 32 ||
        inputs[4].count != 32 ||
        inputs[5].count != 32 ||
        inputs[6].count != 32 ||
        inputs[7].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [16, 32, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [32]
    const auto* batch_norm_weight = static_cast<const float*>(inputs[3].data);  // [32]
    const auto* batch_norm_bias = static_cast<const float*>(inputs[4].data);  // [32]
    const auto* batch_norm_running_mean = static_cast<const float*>(inputs[5].data);  // [32]
    const auto* batch_norm_running_var = static_cast<const float*>(inputs[6].data);  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1557440 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(778688, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    16, 32, 1, true);
    });

    // cudnn_batch_norm
    auto* batch_norm_out = scratch + 778688;
    parallel_for(778688, stream, [=] __device__ (int i) {
        int c = i / 12167 % 32;
        batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // mean
    auto* mean_out = scratch + 1557376;
    parallel_for(64, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(batch_norm_out + i / 1 * 12167 + i % 1, 12167, 1, Reduce::Mean);
    });

    // sub
    auto* out = static_cast<float*>(output.data);
    parallel_for(778688, stream, [=] __device__ (int i) {
        out[i] = batch_norm_out[i] - mean_out[i / 12167 % 64];
    });
    cudaFreeAsync(scratch, stream);
}
