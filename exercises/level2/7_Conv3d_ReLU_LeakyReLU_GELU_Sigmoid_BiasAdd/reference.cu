#include "primitives.cuh"

// Exercise 2/7: 7_Conv3d_ReLU_LeakyReLU_GELU_Sigmoid_BiasAdd (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 64000 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 32 ||
        inputs[2].count != 6912 ||
        inputs[3].count != 32) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [32, 1, 1, 1]
    const auto* conv_weight = static_cast<const float*>(inputs[2].data);  // [32, 8, 3, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[3].data);  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 320000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(64000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 32, 1, false);
    });

    // relu
    auto* relu_out = scratch + 64000;
    parallel_for(64000, stream, [=] __device__ (int i) {
        relu_out[i] = fmaxf(0.f, convolution_out[i]);
    });

    // leaky_relu
    auto* leaky_relu_out = scratch + 128000;
    parallel_for(64000, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = relu_out[i] >= 0 ? relu_out[i] : 0.01f * relu_out[i];
    });

    // gelu
    auto* gelu_out = scratch + 192000;
    parallel_for(64000, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(leaky_relu_out[i]);
    });

    // sigmoid
    auto* sigmoid_out = scratch + 256000;
    parallel_for(64000, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(gelu_out[i]);
    });

    // add
    auto* out = static_cast<float*>(output.data);
    parallel_for(64000, stream, [=] __device__ (int i) {
        out[i] = sigmoid_out[i] + bias[i / 1000 % 32];
    });
    cudaFreeAsync(scratch, stream);
}
