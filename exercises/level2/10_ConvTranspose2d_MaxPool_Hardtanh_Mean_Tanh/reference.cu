#include "primitives.cuh"

// Exercise 2/10: 10_ConvTranspose2d_MaxPool_Hardtanh_Mean_Tanh (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 128 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 36864 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 64, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 27776 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(18432, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 12, 12}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // max_pool2d_with_indices
    auto* max_pool2d_out = scratch + 18432;
    parallel_for(4608, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, convolution_out, Window{{1, 12, 12}, {1, 6, 6}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // hardtanh
    auto* hardtanh_out = scratch + 23040;
    parallel_for(4608, stream, [=] __device__ (int i) {
        hardtanh_out[i] = fminf(1.0f, fmaxf(-1.0f, max_pool2d_out[i]));
    });

    // mean
    auto* mean_out = scratch + 27648;
    parallel_for(128, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(hardtanh_out + i / 1 * 36 + i % 1, 36, 1, Reduce::Mean);
    });

    // tanh
    auto* out = static_cast<float*>(output.data);
    parallel_for(128, stream, [=] __device__ (int i) {
        out[i] = tanhf(mean_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
