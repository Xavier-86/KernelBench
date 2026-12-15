#include "primitives.cuh"

// Problem 1/64: 64_conv_transposed_1D
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4144 ||
        inputs[0].count != 4112 ||
        inputs[1].count != 192) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 257]
    auto conv1d_transpose_weight = batch_view<const float>(inputs[1]);  // [8, 8, 3]

    // convolution
    auto out = batch_view<float>(output);
    batch.parallel_for(4144, stream, [=] __device__ (int i) {
        out[i] = convolution(i, x, conv1d_transpose_weight, nullptr,
                    Window{{1, 1, 257}, {1, 1, 259}, {1, 1, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 8, 1, true);
    });
}
