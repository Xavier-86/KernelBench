#include "primitives.cuh"

// Exercise 2/48: 48_Conv3d_Scaling_Tanh_Multiply_Sigmoid (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 32000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16 ||
        inputs[3].count != 1296 ||
        inputs[4].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* scaling_factor = static_cast<const float*>(inputs[1].data);  // [16, 1, 1, 1]
    const auto* bias = static_cast<const float*>(inputs[2].data);  // [16, 1, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[3].data);  // [16, 3, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[4].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 128000 * sizeof(float), stream) != cudaSuccess) return;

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
        mul_out[i] = convolution_out[i] * scaling_factor[i / 1000 % 16];
    });

    // tanh
    auto* tanh_out = scratch + 64000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(mul_out[i]);
    });

    // mul
    auto* mul_out_2 = scratch + 96000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out_2[i] = tanh_out[i] * bias[i / 1000 % 16];
    });

    // sigmoid
    auto* out = static_cast<float*>(output.data);
    parallel_for(32000, stream, [=] __device__ (int i) {
        out[i] = sigmoid(mul_out_2[i]);
    });
    cudaFreeAsync(scratch, stream);
}
