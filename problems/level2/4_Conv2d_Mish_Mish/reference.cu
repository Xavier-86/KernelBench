#include "primitives.cuh"

// Problem 2/4: 4_Conv2d_Mish_Mish
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 25600 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [128, 64, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(51200, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // mish
    auto mish_out = scratch.view(25600);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        mish_out[i] = convolution_out[i] * tanhf(softplus(convolution_out[i]));
    });

    // mish
    auto out = batch_view<float>(output);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        out[i] = mish_out[i] * tanhf(softplus(mish_out[i]));
    });
}
