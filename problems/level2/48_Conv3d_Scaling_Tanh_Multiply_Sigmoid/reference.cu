#include "primitives.cuh"

// Problem 2/48: 48_Conv3d_Scaling_Tanh_Multiply_Sigmoid
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 32000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16 ||
        inputs[3].count != 1296 ||
        inputs[4].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto scaling_factor = batch_view<const float>(inputs[1]);  // [16, 1, 1, 1]
    auto bias = batch_view<const float>(inputs[2]);  // [16, 1, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[3]);  // [16, 3, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[4]);  // [16]
    BatchScratch scratch(128000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 16, 1, false);
    });

    // mul
    auto mul_out = scratch.view(32000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out[i] = convolution_out[i] * scaling_factor[i / 1000 % 16];
    });

    // tanh
    auto tanh_out = scratch.view(64000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(mul_out[i]);
    });

    // mul
    auto mul_out_2 = scratch.view(96000);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        mul_out_2[i] = tanh_out[i] * bias[i / 1000 % 16];
    });

    // sigmoid
    auto out = batch_view<float>(output);
    batch.parallel_for(32000, stream, [=] __device__ (int i) {
        out[i] = sigmoid(mul_out_2[i]);
    });
}
