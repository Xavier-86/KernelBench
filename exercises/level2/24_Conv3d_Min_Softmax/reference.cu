#include "primitives.cuh"

// Exercise 2/24: 24_Conv3d_Min_Softmax (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 4800 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1944 ||
        inputs[2].count != 24) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [24, 3, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [24]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 52800 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(48000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 24, 1, false);
    });

    // min
    auto* min_out = scratch + 48000;
    parallel_for(4800, stream, [=] __device__ (int i) {
        min_out[i] = reduce(convolution_out + i / 100 * 1000 + i % 100, 10, 100, Reduce::Min);
    });

    // _softmax
    auto* out = static_cast<float*>(output.data);
    parallel_for(4800, stream, [=] __device__ (int i) {
        out[i] = exp(min_out[i] - reduce(min_out + i - (i / 100 % 24) * 100, 24, 100, Reduce::LogSumExp));
    });
    cudaFreeAsync(scratch, stream);
}
