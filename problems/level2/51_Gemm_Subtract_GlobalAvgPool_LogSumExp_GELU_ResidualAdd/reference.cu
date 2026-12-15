#include "primitives.cuh"

// Problem 2/51: 51_Gemm_Subtract_GlobalAvgPool_LogSumExp_GELU_ResidualAdd
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto subtract = batch_view<const float>(inputs[1]);  // [1024]
    auto gemm_weight = batch_view<const float>(inputs[2]);  // [1024, 128]
    auto gemm_bias = batch_view<const float>(inputs[3]);  // [1024]
    BatchScratch scratch(4102, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = gemm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // sub
    auto sub_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        sub_out[i] = linear_out[i] - subtract[i / 1 % 1024];
    });

    // mean
    auto mean_out = scratch.view(4096);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        mean_out[i] = reduce(sub_out + i / 1 * 1024 + i % 1, 1024, 1, Reduce::Mean);
    });

    // logsumexp
    auto logsumexp_out = scratch.view(4098);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(mean_out + i / 1 * 1 + i % 1, 1, 1, Reduce::LogSumExp);
    });

    // gelu
    auto gelu_out = scratch.view(4100);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(logsumexp_out[i]);
    });

    // add
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i / 128 % 2] + x[i];
    });
}
