#include "primitives.cuh"

// Exercise 2/83: 83_Conv3d_GroupNorm_Min_Clamp_Dropout (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 32000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [16, 3, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [16]
    const auto* norm_weight = static_cast<const float*>(inputs[3].data);  // [16]
    const auto* norm_bias = static_cast<const float*>(inputs[4].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 96000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // native_group_norm
    auto* group_norm_out = scratch + 32000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(convolution_out + i / 2000 * 2000, 2000, i % 2000, 1e-05f) * norm_weight[i / 1000 % 16] + norm_bias[i / 1000 % 16];
    });

    // minimum
    auto* minimum_out = scratch + 64000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(group_norm_out[i], 0.0f);
    });

    // clamp
    auto* out = static_cast<float*>(output.data);
    parallel_for(32000, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(0.0f, minimum_out[i]));
    });
    cudaFreeAsync(scratch, stream);
}
