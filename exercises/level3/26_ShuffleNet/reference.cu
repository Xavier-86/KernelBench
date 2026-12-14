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
    const auto* conv11_weight = inputs[9].fp32();
    const auto* conv11_bias = inputs[10].fp32();
    const auto* conv14_weight = inputs[11].fp32();
    const auto* conv14_bias = inputs[12].fp32();
    const auto* conv16_weight = inputs[13].fp32();
    const auto* conv16_bias = inputs[14].fp32();
    const auto* classifier_weight = inputs[15].fp32();
    const auto* classifier_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 50192 * sizeof(float), stream) != cudaSuccess) return;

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

    float* relu_9 = scratch + 36864;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(residual_8[i], 0.f);
    });

    float* pooled_10 = scratch + 40960;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_10[i] = pool(i, relu_9, window, false);
    });

    float* conv11_11 = scratch + 41984;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, pooled_10, conv11_weight, conv11_bias, window, 8, 8, 2, false);
    });

    float* relu_12 = scratch + 43008;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    float* shuffled_13 = scratch + 44032;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int channel = (i / 64) % 8;
        int source = (channel % 2) * 4 + channel / 2;
        shuffled_13[i] = relu_12[i + (source - channel) * 64];
    });

    float* conv14_14 = scratch + 45056;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv14_14[i] = convolution(i, shuffled_13, conv14_weight, conv14_bias, window, 8, 8, 8, false);
    });

    float* relu_15 = scratch + 46080;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    float* conv16_16 = scratch + 47104;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv16_16[i] = convolution(i, relu_15, conv16_weight, conv16_bias, window, 8, 8, 2, false);
    });

    float* residual_17 = scratch + 48128;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_17[i] = pooled_10[i] + conv16_16[i];
    });

    float* relu_18 = scratch + 49152;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(residual_17[i], 0.f);
    });

    float* pooled_19 = scratch + 50176;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_19[i] = pool(i, relu_18, window, true);
    });

    float* classifier_20 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_19[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_20[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
