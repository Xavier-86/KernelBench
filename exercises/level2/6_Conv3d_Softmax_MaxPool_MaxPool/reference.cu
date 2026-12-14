#include "primitives.cuh"

// Exercise 2/6: 6_Conv3d_Softmax_MaxPool_MaxPool (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [16, 3, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 68000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // _softmax
    auto* softmax_out = scratch + 32000;
    parallel_for(32000, stream, [=] __device__ (int i) {
        softmax_out[i] = exp(convolution_out[i] - reduce(convolution_out + i - (i / 1000 % 16) * 1000, 16, 1000, Reduce::LogSumExp));
    });

    // max_pool3d_with_indices
    auto* max_pool3d_out = scratch + 64000;
    parallel_for(4000, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, softmax_out, Window{{10, 10, 10}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // max_pool3d_with_indices
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = pool(i, max_pool3d_out, Window{{5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });
    cudaFreeAsync(scratch, stream);
}
