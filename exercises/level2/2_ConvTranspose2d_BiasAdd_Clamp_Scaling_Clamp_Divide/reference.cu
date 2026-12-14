#include "primitives.cuh"

// Exercise 2/2: 2_ConvTranspose2d_BiasAdd_Clamp_Scaling_Clamp_Divide (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 73728 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 36864 ||
        inputs[3].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [64, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [64, 64, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 368640 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(73728, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // add
    auto* add_out = scratch + 73728;
    parallel_for(73728, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + bias[i / 576 % 64];
    });

    // clamp
    auto* clamp_out = scratch + 147456;
    parallel_for(73728, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(0.0f, add_out[i]));
    });

    // mul
    auto* mul_out = scratch + 221184;
    parallel_for(73728, stream, [=] __device__ (int i) {
        mul_out[i] = clamp_out[i] * 2.0f;
    });

    // clamp
    auto* clamp_out_2 = scratch + 294912;
    parallel_for(73728, stream, [=] __device__ (int i) {
        clamp_out_2[i] = fminf(1.0f, fmaxf(0.0f, mul_out[i]));
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(73728, stream, [=] __device__ (int i) {
        out[i] = clamp_out_2[i] / 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
