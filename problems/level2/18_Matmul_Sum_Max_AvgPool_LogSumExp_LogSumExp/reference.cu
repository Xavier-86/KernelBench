#include "primitives.cuh"

// Problem 2/18: 18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto linear_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto linear_bias = batch_view<const float>(inputs[2]);  // [1024]
    BatchScratch scratch(2056, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = linear_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * linear_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // sum
    auto sum_out = scratch.view(2048);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(linear_out + i / 1 * 1024 + i % 1, 1024, 1, Reduce::Sum);
    });

    // max
    auto max_out = scratch.view(2050);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        max_out[i] = reduce(sum_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Max);
    });

    // mean
    auto mean_out = scratch.view(2052);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(max_out + i / 1 * 1 + i % 1, 1, 1, Reduce::Mean);
    });

    // logsumexp
    auto logsumexp_out = scratch.view(2054);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(mean_out + i / 1 * 1 + i % 1, 1, 1, Reduce::LogSumExp);
    });

    // logsumexp
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(logsumexp_out + i / 1 * 1 + i % 1, 1, 1, Reduce::LogSumExp);
    });
}
