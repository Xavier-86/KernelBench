#include "primitives.cuh"

// Problem 2/22: 22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto matmul_weight = batch_view<const float>(inputs[1]);  // [128, 128]
    auto matmul_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(1028, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 128 % 2, col = i % 128;
        int batch = i / 256;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 16384 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // mul
    auto mul_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = linear_out[i] * 2.0f;
    });

    // add
    auto add_out = scratch.view(512);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        add_out[i] = mul_out[i] + mul_out[i];
    });

    // clamp
    auto clamp_out = scratch.view(768);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(10.0f, fmaxf(-10.0f, add_out[i]));
    });

    // logsumexp
    auto logsumexp_out = scratch.view(1024);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(clamp_out + i / 1 * 128 + i % 1, 128, 1, Reduce::LogSumExp);
    });

    // mish
    auto mish_out = scratch.view(1026);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        mish_out[i] = logsumexp_out[i] * tanhf(softplus(logsumexp_out[i]));
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = logsumexp_out[i] * mish_out[i];
    });
}
