#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv4_weight = inputs[5].fp32();
    const auto* conv4_bias = inputs[6].fp32();
    const auto* conv7_weight = inputs[7].fp32();
    const auto* conv7_bias = inputs[8].fp32();
    const auto* conv9_weight = inputs[9].fp32();
    const auto* conv9_bias = inputs[10].fp32();
    const auto* conv13_weight = inputs[11].fp32();
    const auto* conv13_bias = inputs[12].fp32();
    const auto* conv15_weight = inputs[13].fp32();
    const auto* conv15_bias = inputs[14].fp32();
    const auto* conv18_weight = inputs[15].fp32();
    const auto* conv18_bias = inputs[16].fp32();
    const auto* conv20_weight = inputs[17].fp32();
    const auto* conv20_bias = inputs[18].fp32();
    const auto* classifier_weight = inputs[19].fp32();
    const auto* classifier_bias = inputs[20].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 60432 * sizeof(float), stream) != cudaSuccess) return;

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
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 1, false);
    });

    float* relu_3 = scratch + 12288;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    float* conv4_4 = scratch + 16384;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 8, 8, 1, false);
    });

    float* residual_5 = scratch + 20480;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_5[i] = relu_1[i] + conv4_4[i];
    });

    float* relu_6 = scratch + 24576;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(residual_5[i], 0.f);
    });

    float* conv7_7 = scratch + 28672;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 1, false);
    });

    float* relu_8 = scratch + 32768;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(conv7_7[i], 0.f);
    });

    float* conv9_9 = scratch + 36864;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 8, 1, false);
    });

    float* residual_10 = scratch + 40960;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_10[i] = relu_6[i] + conv9_9[i];
    });

    float* relu_11 = scratch + 45056;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(residual_10[i], 0.f);
    });

    float* pooled_12 = scratch + 49152;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_12[i] = pool(i, relu_11, window, false);
    });

    float* conv13_13 = scratch + 50176;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv13_13[i] = convolution(i, pooled_12, conv13_weight, conv13_bias, window, 8, 8, 1, false);
    });

    float* relu_14 = scratch + 51200;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(conv13_13[i], 0.f);
    });

    float* conv15_15 = scratch + 52224;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv15_15[i] = convolution(i, relu_14, conv15_weight, conv15_bias, window, 8, 8, 1, false);
    });

    float* residual_16 = scratch + 53248;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_16[i] = pooled_12[i] + conv15_15[i];
    });

    float* relu_17 = scratch + 54272;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_17[i] = fmaxf(residual_16[i], 0.f);
    });

    float* conv18_18 = scratch + 55296;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv18_18[i] = convolution(i, relu_17, conv18_weight, conv18_bias, window, 8, 8, 1, false);
    });

    float* relu_19 = scratch + 56320;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_19[i] = fmaxf(conv18_18[i], 0.f);
    });

    float* conv20_20 = scratch + 57344;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv20_20[i] = convolution(i, relu_19, conv20_weight, conv20_bias, window, 8, 8, 1, false);
    });

    float* residual_21 = scratch + 58368;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_21[i] = relu_17[i] + conv20_20[i];
    });

    float* relu_22 = scratch + 59392;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(residual_21[i], 0.f);
    });

    float* pooled_23 = scratch + 60416;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_23[i] = pool(i, relu_22, window, true);
    });

    float* classifier_24 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_23[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_24[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
