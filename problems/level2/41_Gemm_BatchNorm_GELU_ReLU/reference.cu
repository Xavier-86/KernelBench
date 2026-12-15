#include "primitives.cuh"

// Problem 2/41: 41_Gemm_BatchNorm_GELU_ReLU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024 ||
        inputs[6].count != 1024 ||
        inputs[7].count != 1) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto gemm_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto gemm_bias = batch_view<const float>(inputs[2]);  // [1024]
    auto batch_norm_weight = batch_view<const float>(inputs[3]);  // [1024]
    auto batch_norm_bias = batch_view<const float>(inputs[4]);  // [1024]
    auto batch_norm_running_mean = batch_view<const float>(inputs[5]);  // [1024]
    auto batch_norm_running_var = batch_view<const float>(inputs[6]);  // [1024]
    BatchScratch scratch(6144, batch, stream);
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

    // native_batch_norm
    auto batch_norm_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int c = i / 1 % 1024;
        batch_norm_out[i] = (linear_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
    });

    // gelu
    auto gelu_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(batch_norm_out[i]);
    });

    // relu
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, gelu_out[i]);
    });
}
