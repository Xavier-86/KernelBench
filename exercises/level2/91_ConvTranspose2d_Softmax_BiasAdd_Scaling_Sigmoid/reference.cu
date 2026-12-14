#include "primitives.cuh"

// Exercise 2/91: 91_ConvTranspose2d_Softmax_BiasAdd_Scaling_Sigmoid (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 160000 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 128 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [128, 1, 1]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[2].data);  // [64, 128, 4, 4]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[3].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 640000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(160000, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 25, 25}, {1, 4, 4}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // _softmax
    auto* softmax_out = scratch + 160000;
    parallel_for(160000, stream, [=] __device__ (int i) {
        softmax_out[i] = exp(convolution_out[i] - reduce(convolution_out + i - (i / 625 % 128) * 625, 128, 625, Reduce::LogSumExp));
    });

    // add
    auto* add_out = scratch + 320000;
    parallel_for(160000, stream, [=] __device__ (int i) {
        add_out[i] = softmax_out[i] + bias[i / 625 % 128];
    });

    // mul
    auto* mul_out = scratch + 480000;
    parallel_for(160000, stream, [=] __device__ (int i) {
        mul_out[i] = add_out[i] * 2.0f;
    });

    // sigmoid
    auto* out = static_cast<float*>(output.data);
    parallel_for(160000, stream, [=] __device__ (int i) {
        out[i] = sigmoid(mul_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
