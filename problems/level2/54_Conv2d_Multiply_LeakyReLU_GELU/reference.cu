#include "primitives.cuh"

// Problem 2/54: 54_Conv2d_Multiply_LeakyReLU_GELU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 12800 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 36864 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto multiplier = batch_view<const float>(inputs[1]);  // [64, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [64, 64, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(38400, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 64, 1, false);
    });

    // mul
    auto mul_out = scratch.view(12800);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * multiplier[i / 100 % 64];
    });

    // leaky_relu
    auto leaky_relu_out = scratch.view(25600);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = mul_out[i] >= 0 ? mul_out[i] : 0.01f * mul_out[i];
    });

    // gelu
    auto out = batch_view<float>(output);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = gelu(leaky_relu_out[i]);
    });
}
