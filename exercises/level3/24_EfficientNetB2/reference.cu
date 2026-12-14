#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv4_weight = inputs[5].fp32();
    const auto* conv4_bias = inputs[6].fp32();
    const auto* shrink7_weight = inputs[7].fp32();
    const auto* shrink7_bias = inputs[8].fp32();
    const auto* expand9_weight = inputs[9].fp32();
    const auto* expand9_bias = inputs[10].fp32();
    const auto* conv11_weight = inputs[11].fp32();
    const auto* conv11_bias = inputs[12].fp32();
    const auto* conv14_weight = inputs[13].fp32();
    const auto* conv14_bias = inputs[14].fp32();
    const auto* conv16_weight = inputs[15].fp32();
    const auto* conv16_bias = inputs[16].fp32();
    const auto* shrink19_weight = inputs[17].fp32();
    const auto* shrink19_bias = inputs[18].fp32();
    const auto* expand21_weight = inputs[19].fp32();
    const auto* expand21_bias = inputs[20].fp32();
    const auto* conv23_weight = inputs[21].fp32();
    const auto* conv23_bias = inputs[22].fp32();
    const auto* conv25_weight = inputs[23].fp32();
    const auto* conv25_bias = inputs[24].fp32();
    const auto* conv27_weight = inputs[25].fp32();
    const auto* conv27_bias = inputs[26].fp32();
    const auto* shrink30_weight = inputs[27].fp32();
    const auto* shrink30_bias = inputs[28].fp32();
    const auto* expand32_weight = inputs[29].fp32();
    const auto* expand32_bias = inputs[30].fp32();
    const auto* conv34_weight = inputs[31].fp32();
    const auto* conv34_bias = inputs[32].fp32();
    const auto* conv36_weight = inputs[33].fp32();
    const auto* conv36_bias = inputs[34].fp32();
    const auto* conv38_weight = inputs[35].fp32();
    const auto* conv38_bias = inputs[36].fp32();
    const auto* shrink41_weight = inputs[37].fp32();
    const auto* shrink41_bias = inputs[38].fp32();
    const auto* expand43_weight = inputs[39].fp32();
    const auto* expand43_bias = inputs[40].fp32();
    const auto* conv45_weight = inputs[41].fp32();
    const auto* conv45_bias = inputs[42].fp32();
    const auto* classifier_weight = inputs[43].fp32();
    const auto* classifier_bias = inputs[44].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 95568 * sizeof(float), stream) != cudaSuccess) return;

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

    float* silu_3 = scratch + 16384;
    parallel_for(8192, stream, [=] __device__ (int i) {
        silu_3[i] = conv2_2[i] * sigmoid(conv2_2[i]);
    });

    float* conv4_4 = scratch + 24576;
    parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, silu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
    });

    float* silu_5 = scratch + 32768;
    parallel_for(8192, stream, [=] __device__ (int i) {
        silu_5[i] = conv4_4[i] * sigmoid(conv4_4[i]);
    });

    float* pooled_6 = scratch + 40960;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 1, 1}, {1, 16, 16},
                      {1, 16, 16}, {0, 0, 0}, {1, 1, 1}};
        pooled_6[i] = pool(i, silu_5, window, true);
    });

    float* shrink7_7 = scratch + 40992;
    parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink7_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_6[row * 16 + k] * shrink7_weight[col * 16 + k];
        shrink7_7[i] = sum;
    });

    float* silu_8 = scratch + 41000;
    parallel_for(8, stream, [=] __device__ (int i) {
        silu_8[i] = shrink7_7[i] * sigmoid(shrink7_7[i]);
    });

    float* expand9_9 = scratch + 41008;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand9_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_8[row * 4 + k] * expand9_weight[col * 4 + k];
        expand9_9[i] = sum;
    });

    float* gated_10 = scratch + 41040;
    parallel_for(8192, stream, [=] __device__ (int i) {
        gated_10[i] = silu_5[i] * sigmoid(expand9_9[i / 256]);
    });

    float* conv11_11 = scratch + 49232;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, gated_10, conv11_weight, conv11_bias, window, 16, 8, 1, false);
    });

    float* residual_12 = scratch + 53328;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_12[i] = relu_1[i] + conv11_11[i];
    });

    float* pooled_13 = scratch + 57424;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_13[i] = pool(i, residual_12, window, false);
    });

    float* conv14_14 = scratch + 58448;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv14_14[i] = convolution(i, pooled_13, conv14_weight, conv14_bias, window, 8, 16, 1, false);
    });

    float* silu_15 = scratch + 60496;
    parallel_for(2048, stream, [=] __device__ (int i) {
        silu_15[i] = conv14_14[i] * sigmoid(conv14_14[i]);
    });

    float* conv16_16 = scratch + 62544;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv16_16[i] = convolution(i, silu_15, conv16_weight, conv16_bias, window, 16, 16, 16, false);
    });

    float* silu_17 = scratch + 64592;
    parallel_for(2048, stream, [=] __device__ (int i) {
        silu_17[i] = conv16_16[i] * sigmoid(conv16_16[i]);
    });

    float* pooled_18 = scratch + 66640;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_18[i] = pool(i, silu_17, window, true);
    });

    float* shrink19_19 = scratch + 66672;
    parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink19_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_18[row * 16 + k] * shrink19_weight[col * 16 + k];
        shrink19_19[i] = sum;
    });

    float* silu_20 = scratch + 66680;
    parallel_for(8, stream, [=] __device__ (int i) {
        silu_20[i] = shrink19_19[i] * sigmoid(shrink19_19[i]);
    });

    float* expand21_21 = scratch + 66688;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand21_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_20[row * 4 + k] * expand21_weight[col * 4 + k];
        expand21_21[i] = sum;
    });

    float* gated_22 = scratch + 66720;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gated_22[i] = silu_17[i] * sigmoid(expand21_21[i / 64]);
    });

    float* conv23_23 = scratch + 68768;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv23_23[i] = convolution(i, gated_22, conv23_weight, conv23_bias, window, 16, 8, 1, false);
    });

    float* residual_24 = scratch + 69792;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_24[i] = pooled_13[i] + conv23_23[i];
    });

    float* conv25_25 = scratch + 70816;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv25_25[i] = convolution(i, residual_24, conv25_weight, conv25_bias, window, 8, 16, 1, false);
    });

    float* silu_26 = scratch + 72864;
    parallel_for(2048, stream, [=] __device__ (int i) {
        silu_26[i] = conv25_25[i] * sigmoid(conv25_25[i]);
    });

    float* conv27_27 = scratch + 74912;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv27_27[i] = convolution(i, silu_26, conv27_weight, conv27_bias, window, 16, 16, 16, false);
    });

    float* silu_28 = scratch + 76960;
    parallel_for(2048, stream, [=] __device__ (int i) {
        silu_28[i] = conv27_27[i] * sigmoid(conv27_27[i]);
    });

    float* pooled_29 = scratch + 79008;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_29[i] = pool(i, silu_28, window, true);
    });

    float* shrink30_30 = scratch + 79040;
    parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink30_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_29[row * 16 + k] * shrink30_weight[col * 16 + k];
        shrink30_30[i] = sum;
    });

    float* silu_31 = scratch + 79048;
    parallel_for(8, stream, [=] __device__ (int i) {
        silu_31[i] = shrink30_30[i] * sigmoid(shrink30_30[i]);
    });

    float* expand32_32 = scratch + 79056;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand32_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_31[row * 4 + k] * expand32_weight[col * 4 + k];
        expand32_32[i] = sum;
    });

    float* gated_33 = scratch + 79088;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gated_33[i] = silu_28[i] * sigmoid(expand32_32[i / 64]);
    });

    float* conv34_34 = scratch + 81136;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv34_34[i] = convolution(i, gated_33, conv34_weight, conv34_bias, window, 16, 8, 1, false);
    });

    float* residual_35 = scratch + 82160;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_35[i] = residual_24[i] + conv34_34[i];
    });

    float* conv36_36 = scratch + 83184;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv36_36[i] = convolution(i, residual_35, conv36_weight, conv36_bias, window, 8, 16, 1, false);
    });

    float* silu_37 = scratch + 85232;
    parallel_for(2048, stream, [=] __device__ (int i) {
        silu_37[i] = conv36_36[i] * sigmoid(conv36_36[i]);
    });

    float* conv38_38 = scratch + 87280;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv38_38[i] = convolution(i, silu_37, conv38_weight, conv38_bias, window, 16, 16, 16, false);
    });

    float* silu_39 = scratch + 89328;
    parallel_for(2048, stream, [=] __device__ (int i) {
        silu_39[i] = conv38_38[i] * sigmoid(conv38_38[i]);
    });

    float* pooled_40 = scratch + 91376;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_40[i] = pool(i, silu_39, window, true);
    });

    float* shrink41_41 = scratch + 91408;
    parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink41_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_40[row * 16 + k] * shrink41_weight[col * 16 + k];
        shrink41_41[i] = sum;
    });

    float* silu_42 = scratch + 91416;
    parallel_for(8, stream, [=] __device__ (int i) {
        silu_42[i] = shrink41_41[i] * sigmoid(shrink41_41[i]);
    });

    float* expand43_43 = scratch + 91424;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand43_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_42[row * 4 + k] * expand43_weight[col * 4 + k];
        expand43_43[i] = sum;
    });

    float* gated_44 = scratch + 91456;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gated_44[i] = silu_39[i] * sigmoid(expand43_43[i / 64]);
    });

    float* conv45_45 = scratch + 93504;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv45_45[i] = convolution(i, gated_44, conv45_weight, conv45_bias, window, 16, 8, 1, false);
    });

    float* residual_46 = scratch + 94528;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_46[i] = residual_35[i] + conv45_45[i];
    });

    float* pooled_47 = scratch + 95552;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_47[i] = pool(i, residual_46, window, true);
    });

    float* classifier_48 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_47[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_48[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
