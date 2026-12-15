#include "primitives.cuh"

// Problem 2/76: 76_Gemm_Add_ReLU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto bias = batch_view<const float>(inputs[1]);  // [1024]
    auto gemm_weight = batch_view<const float>(inputs[2]);  // [1024, 128]
    BatchScratch scratch(4096, batch, stream);
    if (!scratch.data) return;

    // mm
    auto matmul_out = scratch.view(0);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = 0;
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
        matmul_out[i] = sum;
    });

    // add
    auto add_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = matmul_out[i] + bias[i / 1 % 1024];
    });

    // relu
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, add_out[i]);
    });
}
