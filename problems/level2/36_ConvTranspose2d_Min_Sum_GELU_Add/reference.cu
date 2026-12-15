#include "primitives.cuh"

// Problem 2/36: 36_ConvTranspose2d_Min_Sum_GELU_Add
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 48 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 1 ||
        inputs[2].count != 73728 ||
        inputs[3].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [1, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [64, 128, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [128]
    BatchScratch scratch(148704, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(147456, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // min
    auto min_out = scratch.view(147456);
    batch.parallel_for(1152, stream, [=] __device__ (int i) {
        min_out[i] = reduce(convolution_out + i / 576 * 73728 + i % 576, 128, 576, Reduce::Min);
    });

    // sum
    auto sum_out = scratch.view(148608);
    batch.parallel_for(48, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(min_out + i / 24 * 576 + i % 24, 24, 24, Reduce::Sum);
    });

    // gelu
    auto gelu_out = scratch.view(148656);
    batch.parallel_for(48, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(sum_out[i]);
    });

    // add
    auto out = batch_view<float>(output);
    batch.parallel_for(48, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i] + bias[0];
    });
}
