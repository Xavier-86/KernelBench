#include "primitives.cuh"

// Exercise 2/65: 65_Conv2d_AvgPool_Sigmoid_Sum (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 13824 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // avg_pool2d
    auto* avg_pool2d_out = scratch + 12800;
    parallel_for(512, stream, [=] __device__ (int i) {
        avg_pool2d_out[i] = pool(i, convolution_out, Window{{1, 10, 10}, {1, 2, 2}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // sigmoid
    auto* sigmoid_out = scratch + 13312;
    parallel_for(512, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(avg_pool2d_out[i]);
    });

    // sum
    auto* out = static_cast<float*>(output.data);
    parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(sigmoid_out + i / 1 * 256 + i % 1, 256, 1, Reduce::Sum);
    });
    cudaFreeAsync(scratch, stream);
}
