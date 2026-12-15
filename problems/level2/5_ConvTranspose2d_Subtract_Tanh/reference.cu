#include "primitives.cuh"

// Problem 2/5: 5_ConvTranspose2d_Subtract_Tanh
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 80000 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 64 ||
        inputs[2].count != 65536 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [64, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [64, 64, 4, 4]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(160000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(80000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 25, 25}, {1, 4, 4}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // sub
    auto sub_out = scratch.view(80000);
    batch.parallel_for(80000, stream, [=] __device__ (int i) {
        sub_out[i] = convolution_out[i] - bias[i / 625 % 64];
    });

    // tanh
    auto out = batch_view<float>(output);
    batch.parallel_for(80000, stream, [=] __device__ (int i) {
        out[i] = tanhf(sub_out[i]);
    });
}
