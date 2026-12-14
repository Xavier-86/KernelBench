#include "primitives.cuh"

// Exercise 2/78: 78_ConvTranspose3d_Max_Max_Sum (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 54 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 256000 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [32, 64, 5, 5, 5]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1731200 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(1557376, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // max_pool3d_with_indices
    auto* max_pool3d_out = scratch + 1557376;
    parallel_for(170368, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, convolution_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // max_pool3d_with_indices
    auto* max_pool3d_out_2 = scratch + 1727744;
    parallel_for(3456, stream, [=] __device__ (int i) {
        max_pool3d_out_2[i] = pool(i, max_pool3d_out, Window{{11, 11, 11}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // sum
    auto* out = static_cast<float*>(output.data);
    parallel_for(54, stream, [=] __device__ (int i) {
        out[i] = reduce(max_pool3d_out_2 + i / 27 * 1728 + i % 27, 64, 27, Reduce::Sum);
    });
    cudaFreeAsync(scratch, stream);
}
