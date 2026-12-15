#include "primitives.cuh"

// Problem 2/87: 87_Conv2d_Subtract_Subtract_Mish
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 12800 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(38400, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // sub
    auto sub_out = scratch.view(12800);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        sub_out[i] = convolution_out[i] - 0.5f;
    });

    // sub
    auto sub_out_2 = scratch.view(25600);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        sub_out_2[i] = sub_out[i] - 0.2f;
    });

    // mish
    auto out = batch_view<float>(output);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = sub_out_2[i] * tanhf(softplus(sub_out_2[i]));
    });
}
