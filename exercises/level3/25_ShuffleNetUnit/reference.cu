#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv5_weight = inputs[5].fp32();
    const auto* conv5_bias = inputs[6].fp32();
    const auto* conv7_weight = inputs[7].fp32();
    const auto* conv7_bias = inputs[8].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 36864 * sizeof(float), stream) != cudaSuccess) return;

    float* conv0_0 = scratch + 0;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 8, 1, false);
    });

    float* relu_1 = scratch + 4096;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(conv0_0[i], 0.f);
    });

    float* conv2_2 = scratch + 8192;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 2, false);
    });

    float* relu_3 = scratch + 12288;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    float* shuffled_4 = scratch + 16384;
    parallel_for(4096, stream, [=] __device__ (int i) {
        int channel = (i / 256) % 8;
        int source = (channel % 2) * 4 + channel / 2;
        shuffled_4[i] = relu_3[i + (source - channel) * 256];
    });

    float* conv5_5 = scratch + 20480;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, shuffled_4, conv5_weight, conv5_bias, window, 8, 8, 8, false);
    });

    float* relu_6 = scratch + 24576;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    float* conv7_7 = scratch + 28672;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 2, false);
    });

    float* residual_8 = scratch + 32768;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_8[i] = relu_1[i] + conv7_7[i];
    });

    float* relu_9 = output.fp32();
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(residual_8[i], 0.f);
    });
    cudaFreeAsync(scratch, stream);
}
