#include "primitives.cuh"

// Exercise 2/25: 25_Conv2d_Min_Tanh_Tanh (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 200 ||
        inputs[0].count != 4608 ||
        inputs[1].count != 9216 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 16, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 13200 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    16, 64, 1, false);
    });

    // min
    auto* min_out = scratch + 12800;
    parallel_for(200, stream, [=] __device__ (int i) {
        min_out[i] = reduce(convolution_out + i / 100 * 6400 + i % 100, 64, 100, Reduce::Min);
    });

    // tanh
    auto* tanh_out = scratch + 13000;
    parallel_for(200, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(min_out[i]);
    });

    // tanh
    auto* out = static_cast<float*>(output.data);
    parallel_for(200, stream, [=] __device__ (int i) {
        out[i] = tanhf(tanh_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
