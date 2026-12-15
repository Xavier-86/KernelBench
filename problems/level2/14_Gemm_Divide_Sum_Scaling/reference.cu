#include "primitives.cuh"

// Problem 2/14: 14_Gemm_Divide_Sum_Scaling
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto weight = batch_view<const float>(inputs[1]);  // [128, 128]
    BatchScratch scratch(514, batch, stream);
    if (!scratch.data) return;

    // mm
    auto matmul_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 128 % 2, col = i % 128;
        int batch = i / 256;
        float sum = 0;
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * weight[batch * 16384 + j * 1 + col * 128];
        matmul_out[i] = sum;
    });

    // div
    auto div_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        div_out[i] = matmul_out[i] / 2.0f;
    });

    // sum
    auto sum_out = scratch.view(512);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(div_out + i / 1 * 128 + i % 1, 128, 1, Reduce::Sum);
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = sum_out[i] * 1.5f;
    });
}
