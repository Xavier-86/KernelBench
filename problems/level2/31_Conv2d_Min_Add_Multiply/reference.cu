#include "primitives.cuh"

// Problem 2/31: 31_Conv2d_Min_Add_Multiply
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [128, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [128, 64, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [128]
    BatchScratch scratch(76800, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // minimum
    auto minimum_out = scratch.view(25600);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(convolution_out[i], 0.5f);
    });

    // add
    auto add_out = scratch.view(51200);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        add_out[i] = minimum_out[i] + bias[i / 100 % 128];
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        out[i] = add_out[i] * 2.0f;
    });
}
