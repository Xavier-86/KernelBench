#include "primitives.cuh"

// Problem 2/64: 64_Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU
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

    // logsumexp
    auto logsumexp_out = scratch.view(2048);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(linear_out + i / 1 * 1024 + i % 1, 1024, 1, Reduce::LogSumExp);
    });

    // leaky_relu
    auto leaky_relu_out = scratch.view(2050);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = logsumexp_out[i] >= 0 ? logsumexp_out[i] : 0.01f * logsumexp_out[i];
    });

    // leaky_relu
    auto leaky_relu_out_2 = scratch.view(2052);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        leaky_relu_out_2[i] = leaky_relu_out[i] >= 0 ? leaky_relu_out[i] : 0.01f * leaky_relu_out[i];
    });

    // gelu
    auto gelu_out = scratch.view(2054);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(leaky_relu_out_2[i]);
    });

    // gelu
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = gelu(gelu_out[i]);
    });
}
