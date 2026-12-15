#include "primitives.cuh"

// Problem 2/70: 70_Gemm_Sigmoid_Scaling_ResidualAdd
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 128]
    auto gemm_weight = batch_view<const float>(inputs[1]);  // [128, 128]
    auto gemm_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(768, batch, stream);
    if (!scratch.data) return;

    // addmm
    auto linear_out = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 128 % 2, col = i % 128;
        int batch = i / 256;
        float sum = gemm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 16384 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // sigmoid
    auto sigmoid_out = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(linear_out[i]);
    });

    // mul
    auto mul_out = scratch.view(512);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * 2.0f;
    });

    // add
    auto out = batch_view<float>(output);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = mul_out[i] + linear_out[i];
    });
}
