#include "primitives.cuh"

// Exercise 2/44: 44_ConvTranspose2d_Multiply_GlobalAvgPool_GlobalAvgPool_Mean (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 128, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 295168 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(147456, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // mul
    auto* mul_out = scratch + 147456;
    parallel_for(147456, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * 0.5f;
    });

    // mean
    auto* mean_out = scratch + 294912;
    parallel_for(256, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(mul_out + i / 1 * 576 + i % 1, 576, 1, Reduce::Mean);
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = reduce(mean_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
