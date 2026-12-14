#include "primitives.cuh"

// Exercise 2/51: 51_Gemm_Subtract_GlobalAvgPool_LogSumExp_GELU_ResidualAdd (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* subtract = static_cast<const float*>(inputs[1].data);  // [1024]
    const auto* gemm_weight = static_cast<const float*>(inputs[2].data);  // [1024, 128]
    const auto* gemm_bias = static_cast<const float*>(inputs[3].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 4102 * sizeof(float), stream) != cudaSuccess) return;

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

    // sub
    auto* sub_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        sub_out[i] = linear_out[i] - subtract[i / 1 % 1024];
    });

    // mean
    auto* mean_out = scratch + 4096;
    parallel_for(2, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(sub_out + i / 1 * 1024 + i % 1, 1024, 1, Reduce::Mean);
    });

    // logsumexp
    auto* logsumexp_out = scratch + 4098;
    parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(mean_out + i / 1 * 1 + i % 1, 1, 1, Reduce::LogSumExp);
    });

    // gelu
    auto* gelu_out = scratch + 4100;
    parallel_for(2, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(logsumexp_out[i]);
    });

    // add
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i / 128 % 2] + x[i];
    });
    cudaFreeAsync(scratch, stream);
}
