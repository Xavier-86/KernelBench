#include "channel_softmax.cuh"

// Problem 2/24: 24_Conv3d_Min_Softmax
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4800 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1944 ||
        inputs[2].count != 24) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto conv_weight = batch_view<const float>(inputs[1]);  // [24, 3, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[2]);  // [24]
    BatchScratch scratch(52800, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(48000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    3, 24, 1, false);
    });

    // min
    auto min_out = scratch.view(48000);
    batch.parallel_for(4800, stream, [=] __device__ (int i) {
        min_out[i] = reduce(convolution_out + i / 100 * 1000 + i % 100, 10, 100, Reduce::Min);
    });

    // _softmax
    auto out = batch_view<float>(output);
    channel_softmax(batch, min_out, out, 2, 24, 100, stream);
}
