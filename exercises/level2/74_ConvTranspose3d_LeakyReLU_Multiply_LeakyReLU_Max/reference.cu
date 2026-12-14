#include "primitives.cuh"

// Exercise 2/74: 74_ConvTranspose3d_LeakyReLU_Multiply_LeakyReLU_Max (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 110592 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 32 ||
        inputs[2].count != 13824 ||
        inputs[3].count != 32) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 12, 12, 12]
    const auto* multiplier = static_cast<const float*>(inputs[1].data);  // [32, 1, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [16, 32, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 3538944 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(884736, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    16, 32, 1, true);
    });

    // leaky_relu
    auto* leaky_relu_out = scratch + 884736;
    parallel_for(884736, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = convolution_out[i] >= 0 ? convolution_out[i] : 0.2f * convolution_out[i];
    });

    // mul
    auto* mul_out = scratch + 1769472;
    parallel_for(884736, stream, [=] __device__ (int i) {
        mul_out[i] = leaky_relu_out[i] * multiplier[i / 13824 % 32];
    });

    // leaky_relu
    auto* leaky_relu_out_2 = scratch + 2654208;
    parallel_for(884736, stream, [=] __device__ (int i) {
        leaky_relu_out_2[i] = mul_out[i] >= 0 ? mul_out[i] : 0.2f * mul_out[i];
    });

    // max_pool3d_with_indices
    auto* out = static_cast<float*>(output.data);
    parallel_for(110592, stream, [=] __device__ (int i) {
        out[i] = pool(i, leaky_relu_out_2, Window{{24, 24, 24}, {12, 12, 12}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });
    cudaFreeAsync(scratch, stream);
}
