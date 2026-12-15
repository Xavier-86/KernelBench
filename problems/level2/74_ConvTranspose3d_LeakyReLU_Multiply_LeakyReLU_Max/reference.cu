#include "primitives.cuh"

// Problem 2/74: 74_ConvTranspose3d_LeakyReLU_Multiply_LeakyReLU_Max
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 110592 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 32 ||
        inputs[2].count != 13824 ||
        inputs[3].count != 32) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 12, 12, 12]
    auto multiplier = batch_view<const float>(inputs[1]);  // [32, 1, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [16, 32, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [32]
    BatchScratch scratch(3538944, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(884736, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    16, 32, 1, true);
    });

    // leaky_relu
    auto leaky_relu_out = scratch.view(884736);
    batch.parallel_for(884736, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = convolution_out[i] >= 0 ? convolution_out[i] : 0.2f * convolution_out[i];
    });

    // mul
    auto mul_out = scratch.view(1769472);
    batch.parallel_for(884736, stream, [=] __device__ (int i) {
        mul_out[i] = leaky_relu_out[i] * multiplier[i / 13824 % 32];
    });

    // leaky_relu
    auto leaky_relu_out_2 = scratch.view(2654208);
    batch.parallel_for(884736, stream, [=] __device__ (int i) {
        leaky_relu_out_2[i] = mul_out[i] >= 0 ? mul_out[i] : 0.2f * mul_out[i];
    });

    // max_pool3d_with_indices
    auto out = batch_view<float>(output);
    batch.parallel_for(110592, stream, [=] __device__ (int i) {
        out[i] = pool(i, leaky_relu_out_2, Window{{24, 24, 24}, {12, 12, 12}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });
}
