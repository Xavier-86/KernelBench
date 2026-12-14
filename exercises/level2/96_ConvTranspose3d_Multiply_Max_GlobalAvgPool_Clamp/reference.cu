#include "primitives.cuh"

// Exercise 2/96: 96_ConvTranspose3d_Multiply_Max_GlobalAvgPool_Clamp (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 32 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [3, 16, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 821312 * sizeof(float), stream) != cudaSuccess) return;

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
        mul_out[i] = convolution_out[i] * 0.5f;
    });

    // max_pool3d_with_indices
    auto* max_pool3d_out = scratch + 778688;
    parallel_for(42592, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, mul_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // mean
    auto* mean_out = scratch + 821280;
    parallel_for(32, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(max_pool3d_out + i / 1 * 1331 + i % 1, 1331, 1, Reduce::Mean);
    });

    // clamp
    auto* out = static_cast<float*>(output.data);
    parallel_for(32, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(0.0f, mean_out[i]));
    });
    cudaFreeAsync(scratch, stream);
}
