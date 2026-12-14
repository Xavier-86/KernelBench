#include "primitives.cuh"

// Exercise 2/26: 26_ConvTranspose3d_Add_HardSwish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 1769472 ||
        inputs[2].count != 64 ||
        inputs[3].count != 55296 ||
        inputs[4].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 12]
    const auto* add_input = static_cast<const float*>(inputs[1].data);  // [2, 64, 24, 24, 24]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[3].data);  // [32, 64, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[4].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 5308416 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(1769472, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // add
    auto* add_out = scratch + 1769472;
    parallel_for(1769472, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + add_input[i];
    });

    // hardswish
    auto* hardswish_out = scratch + 3538944;
    parallel_for(1769472, stream, [=] __device__ (int i) {
        hardswish_out[i] = add_out[i] * fminf(1.f, fmaxf(0.f, (add_out[i] + 3.f) / 6.f));
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(1769472, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * hardswish_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
