#include "primitives.cuh"

// Problem 2/35: 35_Conv2d_Subtract_HardSwish_MaxPool_Mish
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 6400 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [128, 64, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(83200, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, false);
    });

    // sub
    auto sub_out = scratch.view(25600);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        sub_out[i] = convolution_out[i] - 0.5f;
    });

    // hardswish
    auto hardswish_out = scratch.view(51200);
    batch.parallel_for(25600, stream, [=] __device__ (int i) {
        hardswish_out[i] = sub_out[i] * fminf(1.f, fmaxf(0.f, (sub_out[i] + 3.f) / 6.f));
    });

    // max_pool2d_with_indices
    auto max_pool2d_out = scratch.view(76800);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, hardswish_out, Window{{1, 10, 10}, {1, 5, 5}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // mish
    auto out = batch_view<float>(output);
    batch.parallel_for(6400, stream, [=] __device__ (int i) {
        out[i] = max_pool2d_out[i] * tanhf(softplus(max_pool2d_out[i]));
    });
}
