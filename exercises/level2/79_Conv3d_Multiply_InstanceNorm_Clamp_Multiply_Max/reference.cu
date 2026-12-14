#include "primitives.cuh"

// Exercise 2/79: 79_Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* multiplier = static_cast<const float*>(inputs[1].data);  // [16, 1, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[2].data);  // [16, 3, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[3].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 160000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // mul
    auto* mul_out = scratch + 32000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * multiplier[i / 1000 % 16];
    });

    // native_batch_norm
    auto* batch_norm_out = scratch + 64000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        batch_norm_out[i] = normalize(mul_out + i / 1000 * 1000, 1000, i % 1000, 1e-05f);
    });

    // clamp
    auto* clamp_out = scratch + 96000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, batch_norm_out[i]));
    });

    // mul
    auto* mul_out_2 = scratch + 128000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out_2[i] = clamp_out[i] * multiplier[i / 1000 % 16];
    });

    // max
    auto* out = static_cast<float*>(output.data);
    parallel_for(2000, stream, [=] __device__ (int i) {
        out[i] = reduce(mul_out_2 + i / 1000 * 16000 + i % 1000, 16, 1000, Reduce::Max);
    });
    cudaFreeAsync(scratch, stream);
}
