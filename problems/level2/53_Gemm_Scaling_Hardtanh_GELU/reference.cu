#include "primitives.cuh"

// Problem 2/53: 53_Gemm_Scaling_Hardtanh_GELU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto gemm_weight = batch_view<const float>(inputs[1]);  // [1024, 128]
    auto gemm_bias = batch_view<const float>(inputs[2]);  // [1024]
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

    // mul
    auto mul_out = scratch.view(2048);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        mul_out[i] = linear_out[i] * 0.5f;
    });

    // hardtanh
    auto hardtanh_out = scratch.view(4096);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        hardtanh_out[i] = fminf(2.0f, fmaxf(-2.0f, mul_out[i]));
    });

    // gelu
    auto out = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = gelu(hardtanh_out[i]);
    });
}
