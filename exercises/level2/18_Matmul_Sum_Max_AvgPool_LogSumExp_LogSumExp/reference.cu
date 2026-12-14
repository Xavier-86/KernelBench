#include "primitives.cuh"

// Exercise 2/18: 18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* linear_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* linear_bias = static_cast<const float*>(inputs[2].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 2056 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = linear_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * linear_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // sum
    auto* sum_out = scratch + 2048;
    parallel_for(2, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(linear_out + i / 1 * 1024 + i % 1, 1024, 1, Reduce::Sum);
    });

    // max
    auto* max_out = scratch + 2050;
    parallel_for(2, stream, [=] __device__ (int i) {
        max_out[i] = reduce(sum_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Max);
    });

    // mean
    auto* mean_out = scratch + 2052;
    parallel_for(2, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(max_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Mean);
    });

    // logsumexp
    auto* logsumexp_out = scratch + 2054;
    parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(mean_out + i / 1 * 1 + i % 1, 1, 1, Reduce::LogSumExp);
    });

    // logsumexp
    auto* out = static_cast<float*>(output.data);
    parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(logsumexp_out + i / 1 * 1 + i % 1, 1, 1, Reduce::LogSumExp);
    });
    cudaFreeAsync(scratch, stream);
}
