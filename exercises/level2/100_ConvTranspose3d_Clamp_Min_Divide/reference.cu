#include "primitives.cuh"

// Exercise 2/100: 100_ConvTranspose3d_Clamp_Min_Divide (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 3114752 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 221184 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 128, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 6229504 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(3114752, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // clamp
    auto* clamp_out = scratch + 3114752;
    parallel_for(3114752, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(3e+38f, fmaxf(-1.0f, convolution_out[i]));
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(3114752, stream, [=] __device__ (int i) {
        out[i] = clamp_out[i] / 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
