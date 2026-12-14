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
    const auto* conv10_weight = inputs[9].fp32();
    const auto* conv10_bias = inputs[10].fp32();
    const auto* conv12_weight = inputs[11].fp32();
    const auto* conv12_bias = inputs[12].fp32();
    const auto* conv14_weight = inputs[13].fp32();
    const auto* conv14_bias = inputs[14].fp32();
    const auto* conv17_weight = inputs[15].fp32();
    const auto* conv17_bias = inputs[16].fp32();
    const auto* conv19_weight = inputs[17].fp32();
    const auto* conv19_bias = inputs[18].fp32();
    const auto* conv21_weight = inputs[19].fp32();
    const auto* conv21_bias = inputs[20].fp32();
    const auto* conv24_weight = inputs[21].fp32();
    const auto* conv24_bias = inputs[22].fp32();
    const auto* conv26_weight = inputs[23].fp32();
    const auto* conv26_bias = inputs[24].fp32();
    const auto* conv28_weight = inputs[25].fp32();
    const auto* conv28_bias = inputs[26].fp32();
    const auto* hidden_weight = inputs[27].fp32();
    const auto* hidden_bias = inputs[28].fp32();
    const auto* classifier_weight = inputs[29].fp32();
    const auto* classifier_bias = inputs[30].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 23920 * sizeof(float), stream) != cudaSuccess) return;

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

    float* pooled_4 = scratch + 16384;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_4[i] = pool(i, relu_3, window, false);
    });

    float* conv5_5 = scratch + 17408;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, pooled_4, conv5_weight, conv5_bias, window, 8, 8, 1, false);
    });

    float* relu_6 = scratch + 18432;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    float* conv7_7 = scratch + 19456;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 1, false);
    });

    float* relu_8 = scratch + 20480;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(conv7_7[i], 0.f);
    });

    float* pooled_9 = scratch + 21504;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_9[i] = pool(i, relu_8, window, false);
    });

    float* conv10_10 = scratch + 21760;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv10_10[i] = convolution(i, pooled_9, conv10_weight, conv10_bias, window, 8, 8, 1, false);
    });

    float* relu_11 = scratch + 22016;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    float* conv12_12 = scratch + 22272;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv12_12[i] = convolution(i, relu_11, conv12_weight, conv12_bias, window, 8, 8, 1, false);
    });

    float* relu_13 = scratch + 22528;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_13[i] = fmaxf(conv12_12[i], 0.f);
    });

    float* conv14_14 = scratch + 22784;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv14_14[i] = convolution(i, relu_13, conv14_weight, conv14_bias, window, 8, 8, 1, false);
    });

    float* relu_15 = scratch + 23040;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    float* pooled_16 = scratch + 23296;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_16[i] = pool(i, relu_15, window, false);
    });

    float* conv17_17 = scratch + 23360;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv17_17[i] = convolution(i, pooled_16, conv17_weight, conv17_bias, window, 8, 8, 1, false);
    });

    float* relu_18 = scratch + 23424;
    parallel_for(64, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(conv17_17[i], 0.f);
    });

    float* conv19_19 = scratch + 23488;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 8, 8, 1, false);
    });

    float* relu_20 = scratch + 23552;
    parallel_for(64, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    float* conv21_21 = scratch + 23616;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 8, 8, 1, false);
    });

    float* relu_22 = scratch + 23680;
    parallel_for(64, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(conv21_21[i], 0.f);
    });

    float* pooled_23 = scratch + 23744;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_23[i] = pool(i, relu_22, window, false);
    });

    float* conv24_24 = scratch + 23760;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv24_24[i] = convolution(i, pooled_23, conv24_weight, conv24_bias, window, 8, 8, 1, false);
    });

    float* relu_25 = scratch + 23776;
    parallel_for(16, stream, [=] __device__ (int i) {
        relu_25[i] = fmaxf(conv24_24[i], 0.f);
    });

    float* conv26_26 = scratch + 23792;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv26_26[i] = convolution(i, relu_25, conv26_weight, conv26_bias, window, 8, 8, 1, false);
    });

    float* relu_27 = scratch + 23808;
    parallel_for(16, stream, [=] __device__ (int i) {
        relu_27[i] = fmaxf(conv26_26[i], 0.f);
    });

    float* conv28_28 = scratch + 23824;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv28_28[i] = convolution(i, relu_27, conv28_weight, conv28_bias, window, 8, 8, 1, false);
    });

    float* relu_29 = scratch + 23840;
    parallel_for(16, stream, [=] __device__ (int i) {
        relu_29[i] = fmaxf(conv28_28[i], 0.f);
    });

    float* hidden_30 = scratch + 23856;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = hidden_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_29[row * 8 + k] * hidden_weight[col * 8 + k];
        hidden_30[i] = sum;
    });

    float* relu_31 = scratch + 23888;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_31[i] = fmaxf(hidden_30[i], 0.f);
    });

    float* classifier_32 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += relu_31[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_32[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
