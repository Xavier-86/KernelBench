#include "primitives.cuh"

// Problem 2/20: 20_ConvTranspose3d_Sum_ResidualAdd_Multiply_ResidualAdd
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 64 ||
        inputs[2].count != 55296 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [64, 1, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [32, 64, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(7077888, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // add
    auto add_out = scratch.view(1769472);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + bias[i / 13824 % 64];
    });

    // add
    auto add_out_2 = scratch.view(3538944);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        add_out_2[i] = add_out[i] + convolution_out[i];
    });

    // mul
    auto mul_out = scratch.view(5308416);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        mul_out[i] = add_out_2[i] * convolution_out[i];
    });

    // add
    auto out = batch_view<float>(output);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        out[i] = mul_out[i] + convolution_out[i];
    });
}
