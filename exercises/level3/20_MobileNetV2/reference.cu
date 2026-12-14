#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv4_weight = inputs[5].fp32();
    const auto* conv4_bias = inputs[6].fp32();
    const auto* conv6_weight = inputs[7].fp32();
    const auto* conv6_bias = inputs[8].fp32();
    const auto* conv9_weight = inputs[9].fp32();
    const auto* conv9_bias = inputs[10].fp32();
    const auto* conv11_weight = inputs[11].fp32();
    const auto* conv11_bias = inputs[12].fp32();
    const auto* conv13_weight = inputs[13].fp32();
    const auto* conv13_bias = inputs[14].fp32();
    const auto* conv15_weight = inputs[15].fp32();
    const auto* conv15_bias = inputs[16].fp32();
    const auto* conv17_weight = inputs[17].fp32();
    const auto* conv17_bias = inputs[18].fp32();
    const auto* conv19_weight = inputs[19].fp32();
    const auto* conv19_bias = inputs[20].fp32();
    const auto* classifier_weight = inputs[21].fp32();
    const auto* classifier_bias = inputs[22].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 70672 * sizeof(float), stream) != cudaSuccess) return;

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
    parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 16, 1, false);
    });

    float* relu_3 = scratch + 16384;
    parallel_for(8192, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    float* conv4_4 = scratch + 24576;
    parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
    });

    float* relu_5 = scratch + 32768;
    parallel_for(8192, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    float* conv6_6 = scratch + 40960;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 16, 8, 1, false);
    });

    float* residual_7 = scratch + 45056;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_7[i] = relu_1[i] + conv6_6[i];
    });

    float* pooled_8 = scratch + 49152;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_8[i] = pool(i, residual_7, window, false);
    });

    float* conv9_9 = scratch + 50176;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv9_9[i] = convolution(i, pooled_8, conv9_weight, conv9_bias, window, 8, 16, 1, false);
    });

    float* relu_10 = scratch + 52224;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    float* conv11_11 = scratch + 54272;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 16, 16, 16, false);
    });

    float* relu_12 = scratch + 56320;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    float* conv13_13 = scratch + 58368;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv13_13[i] = convolution(i, relu_12, conv13_weight, conv13_bias, window, 16, 8, 1, false);
    });

    float* residual_14 = scratch + 59392;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_14[i] = pooled_8[i] + conv13_13[i];
    });

    float* conv15_15 = scratch + 60416;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv15_15[i] = convolution(i, residual_14, conv15_weight, conv15_bias, window, 8, 16, 1, false);
    });

    float* relu_16 = scratch + 62464;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_16[i] = fmaxf(conv15_15[i], 0.f);
    });

    float* conv17_17 = scratch + 64512;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv17_17[i] = convolution(i, relu_16, conv17_weight, conv17_bias, window, 16, 16, 16, false);
    });

    float* relu_18 = scratch + 66560;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(conv17_17[i], 0.f);
    });

    float* conv19_19 = scratch + 68608;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 16, 8, 1, false);
    });

    float* residual_20 = scratch + 69632;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_20[i] = residual_14[i] + conv19_19[i];
    });

    float* pooled_21 = scratch + 70656;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_21[i] = pool(i, residual_20, window, true);
    });

    float* classifier_22 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_21[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_22[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
