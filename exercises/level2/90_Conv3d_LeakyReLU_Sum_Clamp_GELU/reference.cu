#include "primitives.cuh"

// Exercise 2/90: 90_Conv3d_LeakyReLU_Sum_Clamp_GELU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 128000 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 64 ||
        inputs[2].count != 13824 ||
        inputs[3].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12, 12]
    const auto* sum_tensor = static_cast<const float*>(inputs[1].data);  // [64, 1, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[2].data);  // [64, 8, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[3].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 512000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(128000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // leaky_relu
    auto* leaky_relu_out = scratch + 128000;
    parallel_for(128000, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = convolution_out[i] >= 0 ? convolution_out[i] : 0.2f * convolution_out[i];
    });

    // add
    auto* add_out = scratch + 256000;
    parallel_for(128000, stream, [=] __device__ (int i) {
        add_out[i] = leaky_relu_out[i] + sum_tensor[i / 1000 % 64];
    });

    // clamp
    auto* clamp_out = scratch + 384000;
    parallel_for(128000, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, add_out[i]));
    });

    // gelu
    auto* out = static_cast<float*>(output.data);
    parallel_for(128000, stream, [=] __device__ (int i) {
        out[i] = gelu(clamp_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
