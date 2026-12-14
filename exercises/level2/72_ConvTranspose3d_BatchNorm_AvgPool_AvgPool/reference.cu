#include "primitives.cuh"

// Exercise 2/72: 72_ConvTranspose3d_BatchNorm_AvgPool_AvgPool (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16 ||
        inputs[5].count != 16 ||
        inputs[6].count != 16 ||
        inputs[7].count != 1) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [3, 16, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [16]
    const auto* batch_norm_weight = static_cast<const float*>(inputs[3].data);  // [16]
    const auto* batch_norm_bias = static_cast<const float*>(inputs[4].data);  // [16]
    const auto* batch_norm_running_mean = static_cast<const float*>(inputs[5].data);  // [16]
    const auto* batch_norm_running_var = static_cast<const float*>(inputs[6].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 821280 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(389344, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // cudnn_batch_norm
    auto* batch_norm_out = scratch + 389344;
    parallel_for(389344, stream, [=] __device__ (int i) {
        int c = i / 12167 % 16;
        batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // avg_pool3d
    auto* avg_pool3d_out = scratch + 778688;
    parallel_for(42592, stream, [=] __device__ (int i) {
        avg_pool3d_out[i] = pool(i, batch_norm_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // avg_pool3d
    auto* out = static_cast<float*>(output.data);
    parallel_for(4000, stream, [=] __device__ (int i) {
        out[i] = pool(i, avg_pool3d_out, Window{{11, 11, 11}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });
    cudaFreeAsync(scratch, stream);
}
