#include "primitives.cuh"

// Exercise 2/38: 38_ConvTranspose3d_AvgPool_Clamp_Softmax_Multiply (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 221184 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 64 ||
        inputs[2].count != 55296 ||
        inputs[3].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 12]
    const auto* scale = static_cast<const float*>(inputs[1].data);  // [1, 64, 1, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [32, 64, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 677376 * sizeof(float), stream) != cudaSuccess) return;

    // avg_pool3d
    auto* avg_pool3d_out = scratch + 0;
    parallel_for(13824, stream, [=] __device__ (int i) {
        avg_pool3d_out[i] = pool(i, x, Window{{12, 12, 12}, {6, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // convolution
    auto* convolution_out = scratch + 13824;
    parallel_for(221184, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, avg_pool3d_out, conv_transpose_weight, conv_transpose_bias,
                    Window{{6, 6, 6}, {12, 12, 12}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // clamp
    auto* clamp_out = scratch + 235008;
    parallel_for(221184, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(0.0f, convolution_out[i]));
    });

    // _softmax
    auto* softmax_out = scratch + 456192;
    parallel_for(221184, stream, [=] __device__ (int i) {
        softmax_out[i] = exp(clamp_out[i] - reduce(clamp_out + i - (i / 1 % 1728) * 1, 1728, 1, Reduce::LogSumExp));
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(221184, stream, [=] __device__ (int i) {
        out[i] = softmax_out[i] * scale[i / 1728 % 64];
    });
    cudaFreeAsync(scratch, stream);
}
