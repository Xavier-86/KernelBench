#include "primitives.cuh"

// Exercise 2/93: 93_ConvTranspose2d_Add_Min_GELU_Multiply (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 173056 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 64, 12, 12]
    const auto* conv_transpose_weight = static_cast<const float*>(inputs[1].data);  // [64, 128, 4, 4]
    const auto* conv_transpose_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 692224 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(173056, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                    Window{{1, 12, 12}, {1, 26, 26}, {1, 4, 4}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}},
                    64, 128, 1, true);
    });

    // add
    auto* add_out = scratch + 173056;
    parallel_for(173056, stream, [=] __device__ (int i) {
        add_out[i] = convolution_out[i] + 0.5f;
    });

    // minimum
    auto* minimum_out = scratch + 346112;
    parallel_for(173056, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(add_out[i], 0.0f);
    });

    // gelu
    auto* gelu_out = scratch + 519168;
    parallel_for(173056, stream, [=] __device__ (int i) {
        gelu_out[i] = gelu(minimum_out[i]);
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(173056, stream, [=] __device__ (int i) {
        out[i] = gelu_out[i] * 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
