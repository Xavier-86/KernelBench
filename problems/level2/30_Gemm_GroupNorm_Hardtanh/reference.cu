#include "primitives.cuh"

// Problem 2/30: 30_Gemm_GroupNorm_Hardtanh
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto gemm_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto gemm_bias = batch_view<const float>(inputs[2]);  // [1024]
    auto group_norm_weight = batch_view<const float>(inputs[3]);  // [1024]
    auto group_norm_bias = batch_view<const float>(inputs[4]);  // [1024]
    BatchScratch scratch(4096, batch, stream);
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

    // native_group_norm
    auto group_norm_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(linear_out + i / 64 * 64, 64, i % 64, 1e-05f) * group_norm_weight[i / 1 % 1024] + group_norm_bias[i / 1 % 1024];
    });

    // hardtanh
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fminf(2.0f, fmaxf(-2.0f, group_norm_out[i]));
    });
}
