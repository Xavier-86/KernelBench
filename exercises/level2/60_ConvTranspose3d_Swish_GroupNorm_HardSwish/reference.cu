#include "group_norm.cuh"
#include "primitives.cuh"

// Exercise 2/60: 60_ConvTranspose3d_Swish_GroupNorm_HardSwish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 389344 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [3, 16, 3, 3, 3]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [16]
    const auto* group_norm_weight = static_cast<const float*>(inputs[3].data);  // [16]
    const auto* group_norm_bias = static_cast<const float*>(inputs[4].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1557376 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(389344, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // sigmoid
    auto* sigmoid_out = scratch + 389344;
    parallel_for(389344, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(convolution_out[i]);
    });

    // mul
    auto* mul_out = scratch + 778688;
    parallel_for(389344, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * convolution_out[i];
    });

    // native_group_norm
    auto* group_norm_out = scratch + 1168032;
    group_norm<<<8, 256, 0, stream>>>(mul_out, group_norm_out, group_norm_weight, group_norm_bias, 48668, 12167, 16);

    // hardswish
    auto* out = static_cast<float*>(output.data);
    parallel_for(389344, stream, [=] __device__ (int i) {
        out[i] = group_norm_out[i] * fminf(1.f, fmaxf(0.f, (group_norm_out[i] + 3.f) / 6.f));
    });
    cudaFreeAsync(scratch, stream);
}
