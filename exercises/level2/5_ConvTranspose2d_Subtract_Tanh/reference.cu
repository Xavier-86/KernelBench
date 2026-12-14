#include "primitives.cuh"

// Exercise 2/5: 5_ConvTranspose2d_Subtract_Tanh (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 80000 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 65536 ||
        inputs[3].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [64, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [64, 64, 4, 4]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 160000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(80000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 25, 25}, {1, 4, 4}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // sub
    auto* sub_out = scratch + 80000;
    parallel_for(80000, stream, [=] __device__ (int i) {
        sub_out[i] = convolution_out[i] - bias[i / 625 % 64];
    });

    // tanh
    auto* out = static_cast<float*>(output.data);
    parallel_for(80000, stream, [=] __device__ (int i) {
        out[i] = tanhf(sub_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
