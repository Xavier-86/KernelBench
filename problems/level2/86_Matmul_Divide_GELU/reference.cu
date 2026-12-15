#include "primitives.cuh"

// Problem 2/86: 86_Matmul_Divide_GELU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto linear_weight = batch_view<const float>(inputs[1]);  // [128, 128]
    auto linear_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(512, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 128 % 2, col = i % 128;
        int batch = i / 256;
        float sum = linear_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * linear_weight[batch * 16384 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // div
    auto div_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        div_out[i] = linear_out[i] / 10.0f;
    });

    // gelu
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = gelu(div_out[i]);
    });
}
