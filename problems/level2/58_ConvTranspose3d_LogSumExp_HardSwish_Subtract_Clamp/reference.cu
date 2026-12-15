#include "primitives.cuh"

// Problem 2/58: 58_ConvTranspose3d_LogSumExp_HardSwish_Subtract_Clamp
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 24334 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 3, 12, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [1, 1, 1, 1]
    auto conv_transpose_weight = batch_view<const float>(inputs[2]);  // [3, 16, 3, 3, 3]
    auto conv_transpose_bias = batch_view<const float>(inputs[3]);  // [16]
    BatchScratch scratch(535348, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(389344, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                    3, 16, 1, true);
    });

    // logsumexp
    auto logsumexp_out = scratch.view(389344);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(convolution_out + i / 12167 * 194672 + i % 12167, 16, 12167, Reduce::LogSumExp);
    });

    // add
    auto add_out = scratch.view(413678);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        add_out[i] = logsumexp_out[i] + 3.0f;
    });

    // sigmoid
    auto sigmoid_out = scratch.view(438012);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(add_out[i]);
    });

    // mul
    auto mul_out = scratch.view(462346);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        mul_out[i] = logsumexp_out[i] * sigmoid_out[i];
    });

    // div
    auto div_out = scratch.view(486680);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        div_out[i] = mul_out[i] / 6.0f;
    });

    // sub
    auto sub_out = scratch.view(511014);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        sub_out[i] = div_out[i] - bias[0];
    });

    // clamp
    auto out = batch_view<float>(output);
    batch.parallel_for(24334, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(-1.0f, sub_out[i]));
    });
}
