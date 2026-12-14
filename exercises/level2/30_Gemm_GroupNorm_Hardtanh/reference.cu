#include "primitives.cuh"

// Exercise 2/30: 30_Gemm_GroupNorm_Hardtanh (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* gemm_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* gemm_bias = static_cast<const float*>(inputs[2].data);  // [1024]
    const auto* group_norm_weight = static_cast<const float*>(inputs[3].data);  // [1024]
    const auto* group_norm_bias = static_cast<const float*>(inputs[4].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 4096 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = gemm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_group_norm
    auto* group_norm_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(linear_out + i / 64 * 64, 64, i % 64, 1e-05f) * group_norm_weight[i / 1 % 1024] + group_norm_bias[i / 1 % 1024];
    });

    // hardtanh
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fminf(2.0f, fmaxf(-2.0f, group_norm_out[i]));
    });
    cudaFreeAsync(scratch, stream);
}
