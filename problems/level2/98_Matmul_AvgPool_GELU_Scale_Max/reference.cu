#include "primitives.cuh"

// Problem 2/98: 98_Matmul_AvgPool_GELU_Scale_Max
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto matmul_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto matmul_bias = batch_view<const float>(inputs[2]);  // [1024]
    BatchScratch scratch(2432, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // avg_pool2d
    auto avg_pool2d_out = scratch.view(2048);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        avg_pool2d_out[i] = pool(i, linear_out, Window{{1, 1, 1024}, {1, 1, 64}, {1, 1, 16}, {1, 1, 16}, {0, 0, 0}, {1, 1, 1}}, true);
    });

    // gelu
    auto gelu_out = scratch.view(2176);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(avg_pool2d_out[i]);
    });

    // mul
    auto mul_out = scratch.view(2304);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        mul_out[i] = gelu_out[i] * 2.0f;
    });

    // max
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(mul_out + i / 1 * 64 + i % 1, 64, 1, Reduce::Max);
    });
}
