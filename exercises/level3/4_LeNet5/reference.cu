#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv3_weight = inputs[3].fp32();
    const auto* conv3_bias = inputs[4].fp32();
    const auto* hidden_weight = inputs[5].fp32();
    const auto* hidden_bias = inputs[6].fp32();
    const auto* classifier_weight = inputs[7].fp32();
    const auto* classifier_bias = inputs[8].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 11584 * sizeof(float), stream) != cudaSuccess) return;

    float* conv0_0 = scratch + 0;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 5, 5},
                      {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
        conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 8, 1, false);
    });

    float* relu_1 = scratch + 4096;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(conv0_0[i], 0.f);
    });

    float* pooled_2 = scratch + 8192;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_2[i] = pool(i, relu_1, window, false);
    });

    float* conv3_3 = scratch + 9216;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 5, 5},
                      {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
        conv3_3[i] = convolution(i, pooled_2, conv3_weight, conv3_bias, window, 8, 8, 1, false);
    });

    float* relu_4 = scratch + 10240;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_4[i] = fmaxf(conv3_3[i], 0.f);
    });

    float* pooled_5 = scratch + 11264;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_5[i] = pool(i, relu_4, window, false);
    });

    float* hidden_6 = scratch + 11520;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = hidden_bias[col];
        for (int k = 0; k < 128; ++k)
            sum += pooled_5[row * 128 + k] * hidden_weight[col * 128 + k];
        hidden_6[i] = sum;
    });

    float* relu_7 = scratch + 11552;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(hidden_6[i], 0.f);
    });

    float* classifier_8 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += relu_7[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_8[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
