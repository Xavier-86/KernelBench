#include "primitives.cuh"

// Exercise 2/47: 47_Conv3d_Mish_Tanh (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 128000 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 32, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 256000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(128000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    32, 64, 1, false);
    });

    // mish
    auto* mish_out = scratch + 128000;
    parallel_for(128000, stream, [=] __device__ (int i) {
        mish_out[i] = convolution_out[i] * tanhf(softplus(convolution_out[i]));
    });

    // tanh
    auto* out = static_cast<float*>(output.data);
    parallel_for(128000, stream, [=] __device__ (int i) {
        out[i] = tanhf(mish_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
