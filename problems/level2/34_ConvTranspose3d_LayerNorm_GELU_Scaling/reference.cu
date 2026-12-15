#include "primitives.cuh"

// Problem 2/34: 34_ConvTranspose3d_LayerNorm_GELU_Scaling
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 4718592 ||
        inputs[0].count != 294912 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 64 ||
        inputs[3].count != 64 ||
        inputs[4].count != 64) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 32, 12, 12, 32]
    auto conv_transpose_weight = batch_view<const float>(inputs[1]);  // [32, 64, 4, 4, 4]
    auto conv_transpose_bias = batch_view<const float>(inputs[2]);  // [64]
    auto layer_norm_weight = batch_view<const float>(inputs[3]);  // [64]
    auto layer_norm_bias = batch_view<const float>(inputs[4]);  // [64]
    BatchScratch scratch(14155776, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(4718592, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 32}, {24, 24, 64}, {4, 4, 4}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    32, 64, 1, true);
    });

    // native_layer_norm
    auto layer_norm_out = scratch.view(4718592);
    batch.parallel_for(4718592, stream, [=] __device__ (int i) {
        layer_norm_out[i] = normalize(convolution_out + i / 64 * 64, 64, i % 64, 1e-05f) * layer_norm_weight[i % 64] + layer_norm_bias[i % 64];
    });

    // gelu
    auto gelu_out = scratch.view(9437184);
    batch.parallel_for(4718592, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(layer_norm_out[i]);
    });

    // mul
    auto out = batch_view<float>(output);
    batch.parallel_for(4718592, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i] * 1.0f;
    });
}
