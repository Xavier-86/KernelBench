#include "primitives.cuh"

// Exercise 1/86: 86_conv_depthwise_separable_2D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 9216 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 72 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 24, 24]
    const auto* depthwise_weight = static_cast<const float*>(inputs[1].data);  // [8, 1, 3, 3]
    const auto* pointwise_weight = static_cast<const float*>(inputs[2].data);  // [8, 8, 1, 1]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 9216 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(9216, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, depthwise_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                    8, 8, 8, false);
    });

    // convolution
    auto* out = static_cast<float*>(output.data);
    parallel_for(9216, stream, [=] __device__ (int i) {
        out[i] = convolution(i, convolution_out, pointwise_weight, nullptr,
                    Window{{1, 24, 24}, {1, 24, 24}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, false);
    });
    cudaFreeAsync(scratch, stream);
}
