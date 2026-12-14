#include "primitives.cuh"

// Exercise 2/19: 19_ConvTranspose2d_GELU_GroupNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 25088 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 36864 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 64, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [64]
    const auto* group_norm_weight = static_cast<const float*>(inputs[3].data);  // [64]
    const auto* group_norm_bias = static_cast<const float*>(inputs[4].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 50176 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(25088, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 14, 14}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // gelu
    auto* gelu_out = scratch + 25088;
    parallel_for(25088, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(convolution_out[i]);
    });

    // native_group_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(25088, stream, [=] __device__ (int i) {
        out[i] = normalize(gelu_out + i / 1568 * 1568, 1568, i % 1568, 1e-05f) * group_norm_weight[i / 196 % 64] + group_norm_bias[i / 196 % 64];
    });
    cudaFreeAsync(scratch, stream);
}
