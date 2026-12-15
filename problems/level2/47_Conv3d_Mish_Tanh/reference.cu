#include "primitives.cuh"

// Problem 2/47: 47_Conv3d_Mish_Tanh
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 128000 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 32, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(256000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    32, 64, 1, false);
    });

    // mish
    auto mish_out = scratch.view(128000);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        mish_out[i] = convolution_out[i] * tanhf(softplus(convolution_out[i]));
    });

    // tanh
    auto out = batch_view<float>(output);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        out[i] = tanhf(mish_out[i]);
    });
}
