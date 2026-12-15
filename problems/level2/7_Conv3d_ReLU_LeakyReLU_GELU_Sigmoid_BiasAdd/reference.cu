#include "primitives.cuh"

// Problem 2/7: 7_Conv3d_ReLU_LeakyReLU_GELU_Sigmoid_BiasAdd
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 64000 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 32 ||
        inputs[2].count != 6912 ||
        inputs[3].count != 32) return;
    auto x = batch_view<const float>(inputs[0]);  // [2, 8, 12, 12, 12]
    auto bias = batch_view<const float>(inputs[1]);  // [32, 1, 1, 1]
    auto conv_weight = batch_view<const float>(inputs[2]);  // [32, 8, 3, 3, 3]
    auto conv_bias = batch_view<const float>(inputs[3]);  // [32]
    BatchScratch scratch(320000, batch, stream);
    if (!scratch.data) return;

    // convolution
    auto convolution_out = scratch.view(0);
    batch.parallel_for(64000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 32, 1, false);
    });

    // relu
    auto relu_out = scratch.view(64000);
    batch.parallel_for(64000, stream, [=] __device__ (int i) {
        relu_out[i] = fmaxf(0.f, convolution_out[i]);
    });

    // leaky_relu
    auto leaky_relu_out = scratch.view(128000);
    batch.parallel_for(64000, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = relu_out[i] >= 0 ? relu_out[i] : 0.01f * relu_out[i];
    });

    // gelu
    auto gelu_out = scratch.view(192000);
    batch.parallel_for(64000, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(leaky_relu_out[i]);
    });

    // sigmoid
    auto sigmoid_out = scratch.view(256000);
    batch.parallel_for(64000, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(gelu_out[i]);
    });

    // add
    auto out = batch_view<float>(output);
    batch.parallel_for(64000, stream, [=] __device__ (int i) {
        out[i] = sigmoid_out[i] + bias[i / 1000 % 32];
    });
}
