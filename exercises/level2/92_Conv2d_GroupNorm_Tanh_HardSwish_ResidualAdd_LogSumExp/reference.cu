#include "primitives.cuh"

// Exercise 2/92: 92_Conv2d_GroupNorm_Tanh_HardSwish_ResidualAdd_LogSumExp (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 200 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    const auto* group_norm_weight = static_cast<const float*>(inputs[3].data);  // [64]
    const auto* group_norm_bias = static_cast<const float*>(inputs[4].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 64000 * sizeof(float), stream) != cudaSuccess) return;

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

    // tanh
    auto* tanh_out = scratch + 25600;
    parallel_for(12800, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(group_norm_out[i]);
    });

    // hardswish
    auto* hardswish_out = scratch + 38400;
    parallel_for(12800, stream, [=] __device__ (int i) {
        hardswish_out[i] = tanh_out[i] * fminf(1.f, fmaxf(0.f, (tanh_out[i] + 3.f) / 6.f));
    });

    // add
    auto* add_out = scratch + 51200;
    parallel_for(12800, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + hardswish_out[i];
    });

    // logsumexp
    auto* out = static_cast<float*>(output.data);
    parallel_for(200, stream, [=] __device__ (int i) {
        out[i] = reduce(add_out + i / 100 * 6400 + i % 100, 64, 100, Reduce::LogSumExp);
    });
    cudaFreeAsync(scratch, stream);
}
