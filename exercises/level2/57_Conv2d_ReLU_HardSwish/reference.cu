#include "primitives.cuh"

// Exercise 2/57: 57_Conv2d_ReLU_HardSwish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 12800 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 8, 12, 12]
    const auto* conv_weight = static_cast<const float*>(inputs[1].data);  // [64, 8, 3, 3]
    const auto* conv_bias = static_cast<const float*>(inputs[2].data);  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 64000 * sizeof(float), stream) != cudaSuccess) return;

    // convolution
    auto* convolution_out = scratch + 0;
    parallel_for(12800, stream, [=] __device__ (int i) {
        convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                    Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                    8, 64, 1, false);
    });

    // relu
    auto* relu_out = scratch + 12800;
    parallel_for(12800, stream, [=] __device__ (int i) {
        relu_out[i] = fmaxf(0.f, convolution_out[i]);
    });

    // add
    auto* add_out = scratch + 25600;
    parallel_for(12800, stream, [=] __device__ (int i) {
        add_out[i] = relu_out[i] + 3.0f;
    });

    // div
    auto* div_out = scratch + 38400;
    parallel_for(12800, stream, [=] __device__ (int i) {
        div_out[i] = add_out[i] / 6.0f;
    });

    // clamp
    auto* clamp_out = scratch + 51200;
    parallel_for(12800, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(0.0f, div_out[i]));
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(12800, stream, [=] __device__ (int i) {
        out[i] = relu_out[i] * clamp_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
