#include "primitives.cuh"

// Problem 2/26: 26_ConvTranspose3d_Add_HardSwish
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 1769472 ||
        inputs[2].count != 64 ||
        inputs[3].count != 55296 ||
        inputs[4].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto add_input = batch_view<const float>(inputs[1]);  // [2, 64, 24, 24, 24]
    auto conv_transpose_weight = batch_view<const float>(inputs[3]);  // [32, 64, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[4]);  // [64]
    BatchScratch scratch(5308416, batch, stream);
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
        add_out[i] = convolution_out[i] + add_input[i];
    });

    // hardswish
    auto hardswish_out = scratch.view(3538944);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        hardswish_out[i] = add_out[i] * fminf(1.f, fmaxf(0.f, (add_out[i] + 3.f) / 6.f));
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(1769472, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * hardswish_out[i];
    });
}
