#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/21: 21_Conv2d_Add_Scale_Sigmoid_GroupNorm
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 6400 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 32 ||
        inputs[2].count != 32 ||
        inputs[3].count != 2304 ||
        inputs[4].count != 32 ||
        inputs[5].count != 32 ||
        inputs[6].count != 32) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [32, 1, 1]
    auto scale = batch_view<const float>(inputs[2]);  // [32, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[3]);  // [32, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[4]);  // [32]
    auto group_norm_weight = batch_view<const float>(inputs[5]);  // [32]
    auto group_norm_bias = batch_view<const float>(inputs[6]);  // [32]
    BatchScratch scratch(25600, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 32, 1, false);
    });

    // add
    auto add_out = scratch.view(6400);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + bias[i / 100 % 32];
    });

    // mul
    auto mul_out = scratch.view(12800);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        mul_out[i] = add_out[i] * scale[i / 100 % 32];
    });

    // sigmoid
    auto sigmoid_out = scratch.view(19200);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(mul_out[i]);
    });

    // native_group_norm
    auto out = batch_view<float>(output);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(
        sigmoid_out, out, group_norm_weight, group_norm_bias, 400, 100, 32);
}
