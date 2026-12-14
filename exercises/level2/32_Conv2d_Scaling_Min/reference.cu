#include "primitives.cuh"

// Exercise 2/32: 32_Conv2d_Scaling_Min (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 200 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [128, 64, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 51200 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // mul
    auto* mul_out = scratch + 25600;
    parallel_for(25600, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * 2.0f;
    });

    // min
    auto* out = static_cast<float*>(output.data);
    parallel_for(200, stream, [=] __device__ (int i) {
        out[i] = reduce(mul_out + i / 100 * 12800 + i % 100, 128, 100, Reduce::Min);
    });
    cudaFreeAsync(scratch, stream);
}
