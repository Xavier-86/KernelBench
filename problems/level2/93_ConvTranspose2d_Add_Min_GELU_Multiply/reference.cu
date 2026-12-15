#include "primitives.cuh"

// Problem 2/93: 93_ConvTranspose2d_Add_Min_GELU_Multiply
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 173056 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 128, 4, 4]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [128]
    BatchScratch scratch(692224, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(173056, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 26, 26}, {1, 4, 4}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // add
    auto add_out = scratch.view(173056);
    batch.parallel_for(173056, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + 0.5f;
    });

    // minimum
    auto minimum_out = scratch.view(346112);
    batch.parallel_for(173056, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(add_out[i], 0.0f);
    });

    // gelu
    auto gelu_out = scratch.view(519168);
    batch.parallel_for(173056, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(minimum_out[i]);
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(173056, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i] * 2.0f;
    });
}
