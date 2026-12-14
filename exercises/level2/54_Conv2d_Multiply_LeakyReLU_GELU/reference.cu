#include "primitives.cuh"

// Exercise 2/54: 54_Conv2d_Multiply_LeakyReLU_GELU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 12800 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 36864 ||
        inputs[3].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* multiplier = static_cast<const float*>(inputs[1].data);  // [64, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[2].data);  // [64, 64, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[3].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 38400 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 64, 1, false);
    });

    // mul
    auto* mul_out = scratch + 12800;
    parallel_for(12800, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * multiplier[i / 100 % 64];
    });

    // leaky_relu
    auto* leaky_relu_out = scratch + 25600;
    parallel_for(12800, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = mul_out[i] >= 0 ? mul_out[i] : 0.01f * mul_out[i];
    });

    // gelu
    auto* out = static_cast<float*>(output.data);
    parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = gelu(leaky_relu_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
