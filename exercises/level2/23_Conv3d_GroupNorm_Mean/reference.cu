#include "primitives.cuh"

// Exercise 2/23: 23_Conv3d_GroupNorm_Mean (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1944 ||
        inputs[2].count != 24 ||
        inputs[3].count != 24 ||
        inputs[4].count != 24) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [24, 3, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [24]
    const auto* group_norm_weight = static_cast<const float*>(inputs[3].data);  // [24]
    const auto* group_norm_bias = static_cast<const float*>(inputs[4].data);  // [24]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 96000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(48000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 24, 1, false);
    });

    // native_group_norm
    auto* group_norm_out = scratch + 48000;
    parallel_for(48000, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(convolution_out + i / 3000 * 3000, 3000, i % 3000, 1e-05f) * group_norm_weight[i / 1000 % 24] + group_norm_bias[i / 1000 % 24];
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(group_norm_out + i / 1 * 24000 + i % 1, 24000, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
