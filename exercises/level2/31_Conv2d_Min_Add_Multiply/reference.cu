#include "primitives.cuh"

// Exercise 2/31: 31_Conv2d_Min_Add_Multiply (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [128, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[2].data);  // [128, 64, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[3].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 76800 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // minimum
    auto* minimum_out = scratch + 25600;
    parallel_for(25600, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(convolution_out[i], 0.5f);
    });

    // add
    auto* add_out = scratch + 51200;
    parallel_for(25600, stream, [=] __device__ (int i) {
        add_out[i] = minimum_out[i] + bias[i / 100 % 128];
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(25600, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
