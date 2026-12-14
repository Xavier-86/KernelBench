#include "primitives.cuh"

// Exercise 2/36: 36_ConvTranspose2d_Min_Sum_GELU_Add (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 48 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 1 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [1, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [64, 128, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 148704 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(147456, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // min
    auto* min_out = scratch + 147456;
    parallel_for(1152, stream, [=] __device__ (int i) {
        min_out[i] = reduce(convolution_out + i / 576 * 73728 + i % 576, 128, 576, Reduce::Min);
    });

    // sum
    auto* sum_out = scratch + 148608;
    parallel_for(48, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(min_out + i / 24 * 576 + i % 24, 24, 24, Reduce::Sum);
    });

    // gelu
    auto* gelu_out = scratch + 148656;
    parallel_for(48, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(sum_out[i]);
    });

    // add
    auto* out = static_cast<float*>(output.data);
    parallel_for(48, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i] + bias[0];
    });
    cudaFreeAsync(scratch, stream);
}
