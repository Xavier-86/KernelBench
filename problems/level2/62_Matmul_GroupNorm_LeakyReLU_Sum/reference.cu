#include "primitives.cuh"

// Problem 2/62: 62_Matmul_GroupNorm_LeakyReLU_Sum
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto fc_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto fc_bias = batch_view<const float>(inputs[2]);  // [1024]
    auto gn_weight = batch_view<const float>(inputs[3]);  // [1024]
    auto gn_bias = batch_view<const float>(inputs[4]);  // [1024]
    BatchScratch scratch(6144, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = fc_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * fc_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_group_norm
    auto group_norm_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(linear_out + i / 2 * 2, 2, i % 2, 1e-05f) * gn_weight[i / 1 % 1024] + gn_bias[i / 1 % 1024];
    });

    // leaky_relu
    auto leaky_relu_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = group_norm_out[i] >= 0 ? group_norm_out[i] : 0.01f * group_norm_out[i];
    });

    // add
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = leaky_relu_out[i] + leaky_relu_out[i];
    });
}
