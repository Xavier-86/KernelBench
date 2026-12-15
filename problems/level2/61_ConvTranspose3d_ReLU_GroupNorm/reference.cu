#include "group_norm.cuh"
#include "primitives.cuh"

// Problem 2/61: 61_ConvTranspose3d_ReLU_GroupNorm
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 702464 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 221184 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 64, 12, 12, 12]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [64, 128, 3, 3, 3]
    auto group_norm_weight = batch_view<const float>(inputs[2]);  // [128]
    auto group_norm_bias = batch_view<const float>(inputs[3]);  // [128]
    BatchScratch scratch(1404928, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(702464, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, nullptr,
                    Window{{12, 12, 12}, {14, 14, 14}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // relu
    auto relu_out = scratch.view(702464);
    batch.parallel_for(702464, stream, [=] __device__ (int i) {
        relu_out[i] = fmaxf(0.f, convolution_out[i]);
    });

    // native_group_norm
    auto out = batch_view<float>(output);
    group_norm<<<batch.grid(16), 256, 0, stream>>>(relu_out, out, group_norm_weight, group_norm_bias, 43904, 2744, 128);
}
