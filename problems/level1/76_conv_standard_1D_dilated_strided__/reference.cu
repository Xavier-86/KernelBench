#include "primitives.cuh"

// Problem 1/76: 76_conv_standard_1D_dilated_strided__
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1328 ||
        inputs[0].count != 4112 ||
        inputs[1].count != 192) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 257]
    auto conv1d_weight = batch_view<const float>(inputs[1]);  // [8, 8, 3]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(1328, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_weight, nullptr,
                    Window{{1, 1, 257}, {1, 1, 83}, {1, 1, 3}, {1, 1, 3}, {0, 0, 0}, {1, 1, 4}},
                    8, 8, 1, false);
    });
}
