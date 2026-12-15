#include "primitives.cuh"

// Problem 2/90: 90_Conv3d_LeakyReLU_Sum_Clamp_GELU
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 128000 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 64 ||
        inputs[2].count != 13824 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12, 12]
    auto sum_tensor = batch_view<const float>(inputs[1]);  // [64, 1, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [64, 8, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(512000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // leaky_relu
    auto leaky_relu_out = scratch.view(128000);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = convolution_out[i] >= 0 ? convolution_out[i] : 0.2f * convolution_out[i];
    });

    // add
    auto add_out = scratch.view(256000);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        add_out[i] = leaky_relu_out[i] + sum_tensor[i / 1000 % 64];
    });

    // clamp
    auto clamp_out = scratch.view(384000);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, add_out[i]));
    });

    // gelu
    auto out = batch_view<float>(output);
    batch.parallel_for(128000, stream, [=] __device__ (int i) {
        out[i] = gelu(clamp_out[i]);
    });
}
