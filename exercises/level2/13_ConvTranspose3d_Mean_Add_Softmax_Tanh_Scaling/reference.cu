#include "primitives.cuh"

// Exercise 2/13: 13_ConvTranspose3d_Mean_Add_Softmax_Tanh_Scaling (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 18432 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 64 ||
        inputs[2].count != 27648 ||
        inputs[3].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 12, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [1, 64, 1, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [16, 64, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 294912 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(221184, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {12, 12, 12}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
                    16, 64, 1, true);
    });

    // mean
    auto* mean_out = scratch + 221184;
    parallel_for(18432, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(convolution_out + i / 144 * 1728 + i % 144, 12, 144, Reduce::Mean);
    });

    // add
    auto* add_out = scratch + 239616;
    parallel_for(18432, stream, [=] __device__ (int i) {
        add_out[i] = mean_out[i] + bias[i / 144 % 64];
    });

    // _softmax
    auto* softmax_out = scratch + 258048;
    parallel_for(18432, stream, [=] __device__ (int i) {
        softmax_out[i] = exp(add_out[i] - reduce(add_out + i - (i / 144 % 64) * 144, 64, 144, Reduce::LogSumExp));
    });

    // tanh
    auto* tanh_out = scratch + 276480;
    parallel_for(18432, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(softmax_out[i]);
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(18432, stream, [=] __device__ (int i) {
        out[i] = tanh_out[i] * 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
