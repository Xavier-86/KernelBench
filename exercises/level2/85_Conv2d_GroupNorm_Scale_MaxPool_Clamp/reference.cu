#include "primitives.cuh"

// Exercise 2/85: 85_Conv2d_GroupNorm_Scale_MaxPool_Clamp (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 512 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 64 ||
        inputs[2].count != 4608 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64 ||
        inputs[5].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* scale = static_cast<const float*>(inputs[1].data);  // [64, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[2].data);  // [64, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[3].data);  // [64]
    const auto* group_norm_weight = static_cast<const float*>(inputs[4].data);  // [64]
    const auto* group_norm_bias = static_cast<const float*>(inputs[5].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 38912 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // native_group_norm
    auto* group_norm_out = scratch + 12800;
    parallel_for(12800, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(convolution_out + i / 400 * 400, 400, i % 400, 1e-05f) * group_norm_weight[i / 100 % 64] + group_norm_bias[i / 100 % 64];
    });

    // mul
    auto* mul_out = scratch + 25600;
    parallel_for(12800, stream, [=] __device__ (int i) {
        mul_out[i] = group_norm_out[i] * scale[i / 100 % 64];
    });

    // max_pool2d_with_indices
    auto* max_pool2d_out = scratch + 38400;
    parallel_for(512, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, mul_out, Window{{1, 10, 10}, {1, 2, 2}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // clamp
    auto* out = static_cast<float*>(output.data);
    parallel_for(512, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(0.0f, max_pool2d_out[i]));
    });
    cudaFreeAsync(scratch, stream);
}
