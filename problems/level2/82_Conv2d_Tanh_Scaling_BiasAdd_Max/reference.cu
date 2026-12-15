#include "primitives.cuh"

// Problem 2/82: 82_Conv2d_Tanh_Scaling_BiasAdd_Max
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 512 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 64 ||
        inputs[2].count != 4608 ||
        inputs[3].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [64, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [64, 8, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [64]
    BatchScratch scratch(51200, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // tanh
    auto tanh_out = scratch.view(12800);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(convolution_out[i]);
    });

    // mul
    auto mul_out = scratch.view(25600);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        mul_out[i] = tanh_out[i] * 2.0f;
    });

    // add
    auto add_out = scratch.view(38400);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        add_out[i] = mul_out[i] + bias[i / 100 % 64];
    });

    // max_pool2d_with_indices
    auto out = batch_view<float>(output);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        out[i] = pool(i, add_out, Window{{1, 10, 10}, {1, 2, 2}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, {1, 1, 1}}, false);
    });
}
