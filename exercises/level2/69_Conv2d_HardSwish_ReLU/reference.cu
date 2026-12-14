#include "primitives.cuh"

// Exercise 2/69: 69_Conv2d_HardSwish_ReLU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 12800 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 25600 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // hardswish
    auto* hardswish_out = scratch + 12800;
    parallel_for(12800, stream, [=] __device__ (int i) {
        hardswish_out[i] = convolution_out[i] * fminf(1.f, fmaxf(0.f, (convolution_out[i] + 3.f) / 6.f));
    });

    // relu
    auto* out = static_cast<float*>(output.data);
    parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, hardswish_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
