#include "primitives.cuh"

// Exercise 2/89: 89_ConvTranspose3d_MaxPool_Softmax_Subtract_Swish_Max (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 3456 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* subtract = static_cast<const float*>(inputs[1].data);  // [16]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [3, 16, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 718848 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(442368, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // max_pool3d_with_indices
    auto* max_pool3d_out = scratch + 442368;
    parallel_for(55296, stream, [=] __device__ (int i) {
        max_pool3d_out[i] = pool(i, convolution_out, Window{{24, 24, 24}, {12, 12, 12}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // _softmax
    auto* softmax_out = scratch + 497664;
    parallel_for(55296, stream, [=] __device__ (int i) {
        softmax_out[i] = exp(max_pool3d_out[i] - reduce(max_pool3d_out + i - (i / 1728 % 16) * 1728, 16, 1728, Reduce::LogSumExp));
    });

    // sub
    auto* sub_out = scratch + 552960;
    parallel_for(55296, stream, [=] __device__ (int i) {
        sub_out[i] = softmax_out[i] - subtract[i / 1728 % 16];
    });

    // sigmoid
    auto* sigmoid_out = scratch + 608256;
    parallel_for(55296, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(sub_out[i]);
    });

    // mul
    auto* mul_out = scratch + 663552;
    parallel_for(55296, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * sub_out[i];
    });

    // max
    auto* out = static_cast<float*>(output.data);
    parallel_for(3456, stream, [=] __device__ (int i) {
        out[i] = reduce(mul_out + i / 1728 * 27648 + i % 1728, 16, 1728, Reduce::Max);
    });
    cudaFreeAsync(scratch, stream);
}
