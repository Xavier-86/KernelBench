#include "primitives.cuh"

// Exercise 2/43: 43_Conv3d_Max_LogSumExp_ReLU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 432 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 32, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 32, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 249264 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(221184, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {12, 12, 12}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, false);
    });

    // max_pool3d_with_indices
    auto* max_pool3d_out = scratch + 221184;
    parallel_for(27648, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, convolution_out, Window{{12, 12, 12}, {6, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // logsumexp
    auto* logsumexp_out = scratch + 248832;
    parallel_for(432, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(max_pool3d_out + i / 216 * 13824 + i % 216, 64, 216, Reduce::LogSumExp);
    });

    // relu
    auto* out = static_cast<float*>(output.data);
    parallel_for(432, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, logsumexp_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
