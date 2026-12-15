#include "primitives.cuh"

// Problem 2/25: 25_Conv2d_Min_Tanh_Tanh
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 200 ||
        inputs[0].count != 4608 ||
        inputs[1].count != 9216 ||
        inputs[2].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 16, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [64, 16, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [64]
    BatchScratch scratch(13200, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    16, 64, 1, false);
    });

    // min
    auto min_out = scratch.view(12800);
    batch.parallel_for(200, stream, [=] __device__ (int i) {
        min_out[i] = reduce(convolution_out + i / 100 * 6400 + i % 100, 64, 100, Reduce::Min);
    });

    // tanh
    auto tanh_out = scratch.view(13000);
    batch.parallel_for(200, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(min_out[i]);
    });

    // tanh
    auto out = batch_view<float>(output);
    batch.parallel_for(200, stream, [=] __device__ (int i) {
        out[i] = tanhf(tanh_out[i]);
    });
}
