#include "primitives.cuh"

// Exercise 2/49: 49_ConvTranspose3d_Softmax_Sigmoid (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [32, 64, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 3538944 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(1769472, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // _softmax
    auto* softmax_out = scratch + 1769472;
    parallel_for(1769472, stream, [=] __device__ (int i) {
        softmax_out[i] = exp(convolution_out[i] - reduce(convolution_out + i - (i / 13824 % 64) * 13824, 64, 13824, Reduce::LogSumExp));
    });

    // sigmoid
    auto* out = static_cast<float*>(output.data);
    parallel_for(1769472, stream, [=] __device__ (int i) {
        out[i] = sigmoid(softmax_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
