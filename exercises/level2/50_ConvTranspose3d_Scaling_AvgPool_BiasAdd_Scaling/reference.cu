#include "primitives.cuh"

// Exercise 2/50: 50_ConvTranspose3d_Scaling_AvgPool_BiasAdd_Scaling (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 42592 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1 ||
        inputs[2].count != 16 ||
        inputs[3].count != 1 ||
        inputs[4].count != 1296 ||
        inputs[5].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* scale1 = static_cast<const float*>(inputs[1].data);  // []
    const auto* bias = static_cast<const float*>(inputs[2].data);  // [16, 1, 1, 1]
    const auto* scale2 = static_cast<const float*>(inputs[3].data);  // []
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[4].data);  // [3, 16, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[5].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 863872 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(389344, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // mul
    auto* mul_out = scratch + 389344;
    parallel_for(389344, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * scale1[0];
    });

    // avg_pool3d
    auto* avg_pool3d_out = scratch + 778688;
    parallel_for(42592, stream, [=] __device__ (int i) {
        avg_pool3d_out[i] = pool(i, mul_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // add
    auto* add_out = scratch + 821280;
    parallel_for(42592, stream, [=] __device__ (int i) {
        add_out[i] = avg_pool3d_out[i] + bias[i / 1331 % 16];
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(42592, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * scale2[0];
    });
    cudaFreeAsync(scratch, stream);
}
