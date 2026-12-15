#include "primitives.cuh"

// Problem 2/16: 16_ConvTranspose2d_Mish_Add_Hardtanh_Scaling
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 73728 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 36864 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 64, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(294912, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 64, 1, true);
    });

    // mish
    auto mish_out = scratch.view(73728);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        mish_out[i] = convolution_out[i] * tanhf(softplus(convolution_out[i]));
    });

    // add
    auto add_out = scratch.view(147456);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        add_out[i] = mish_out[i] + 0.5f;
    });

    // hardtanh
    auto hardtanh_out = scratch.view(221184);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        hardtanh_out[i] = fminf(1.0f, fmaxf(-1.0f, add_out[i]));
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(73728, stream, [=] __device__ (int i) {
        out[i] = hardtanh_out[i] * 2.0f;
    });
}
