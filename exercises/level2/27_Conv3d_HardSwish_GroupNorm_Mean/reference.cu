#include "primitives.cuh"

// Exercise 2/27: 27_Conv3d_HardSwish_GroupNorm_Mean (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 32 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 3072 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 3, 12, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [16, 3, 4, 4, 4]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [16]
    const auto* group_norm_weight = static_cast<const float*>(inputs[3].data);  // [16]
    const auto* group_norm_bias = static_cast<const float*>(inputs[4].data);  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 69984 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(23328, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {9, 9, 9}, {4, 4, 4}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // hardswish
    auto* hardswish_out = scratch + 23328;
    parallel_for(23328, stream, [=] __device__ (int i) {
        hardswish_out[i] = convolution_out[i] * fminf(1.f, fmaxf(0.f, (convolution_out[i] + 3.f) / 6.f));
    });

    // native_group_norm
    auto* group_norm_out = scratch + 46656;
    parallel_for(23328, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(hardswish_out + i / 2916 * 2916, 2916, i % 2916, 1e-05f) * group_norm_weight[i / 729 % 16] + group_norm_bias[i / 729 % 16];
    });

    // mean
    auto* out = static_cast<float*>(output.data);
    parallel_for(32, stream, [=] __device__ (int i) {
        out[i] = reduce(group_norm_out + i / 1 * 729 + i % 1, 729, 1, Reduce::Mean);
    });
    cudaFreeAsync(scratch, stream);
}
