#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto conv2_weight = batch_view<const float>(inputs[3]);
    auto conv2_bias = batch_view<const float>(inputs[4]);
    auto conv5_weight = batch_view<const float>(inputs[5]);
    auto conv5_bias = batch_view<const float>(inputs[6]);
    auto conv7_weight = batch_view<const float>(inputs[7]);
    auto conv7_bias = batch_view<const float>(inputs[8]);
    auto conv10_weight = batch_view<const float>(inputs[9]);
    auto conv10_bias = batch_view<const float>(inputs[10]);
    auto conv12_weight = batch_view<const float>(inputs[11]);
    auto conv12_bias = batch_view<const float>(inputs[12]);
    auto conv14_weight = batch_view<const float>(inputs[13]);
    auto conv14_bias = batch_view<const float>(inputs[14]);
    auto conv16_weight = batch_view<const float>(inputs[15]);
    auto conv16_bias = batch_view<const float>(inputs[16]);
    auto conv19_weight = batch_view<const float>(inputs[17]);
    auto conv19_bias = batch_view<const float>(inputs[18]);
    auto conv21_weight = batch_view<const float>(inputs[19]);
    auto conv21_bias = batch_view<const float>(inputs[20]);
    auto conv23_weight = batch_view<const float>(inputs[21]);
    auto conv23_bias = batch_view<const float>(inputs[22]);
    auto conv25_weight = batch_view<const float>(inputs[23]);
    auto conv25_bias = batch_view<const float>(inputs[24]);
    auto conv28_weight = batch_view<const float>(inputs[25]);
    auto conv28_bias = batch_view<const float>(inputs[26]);
    auto conv30_weight = batch_view<const float>(inputs[27]);
    auto conv30_bias = batch_view<const float>(inputs[28]);
    auto conv32_weight = batch_view<const float>(inputs[29]);
    auto conv32_bias = batch_view<const float>(inputs[30]);
    auto conv34_weight = batch_view<const float>(inputs[31]);
    auto conv34_bias = batch_view<const float>(inputs[32]);
    auto hidden_weight = batch_view<const float>(inputs[33]);
    auto hidden_bias = batch_view<const float>(inputs[34]);
    auto classifier_weight = batch_view<const float>(inputs[35]);
    auto classifier_bias = batch_view<const float>(inputs[36]);

    BatchScratch scratch(24592, batch, stream);
    if (!scratch.data) return;

    auto conv0_0 = scratch.view(0);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 8, 1, false);
    });

    auto relu_1 = scratch.view(4096);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(conv0_0[i], 0.f);
    });

    auto conv2_2 = scratch.view(8192);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 1, false);
    });

    auto relu_3 = scratch.view(12288);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    auto pooled_4 = scratch.view(16384);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_4[i] = pool(i, relu_3, window, false);
    });

    auto conv5_5 = scratch.view(17408);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, pooled_4, conv5_weight, conv5_bias, window, 8, 8, 1, false);
    });

    auto relu_6 = scratch.view(18432);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    auto conv7_7 = scratch.view(19456);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 1, false);
    });

    auto relu_8 = scratch.view(20480);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(conv7_7[i], 0.f);
    });

    auto pooled_9 = scratch.view(21504);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_9[i] = pool(i, relu_8, window, false);
    });

    auto conv10_10 = scratch.view(21760);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv10_10[i] = convolution(i, pooled_9, conv10_weight, conv10_bias, window, 8, 8, 1, false);
    });

    auto relu_11 = scratch.view(22016);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    auto conv12_12 = scratch.view(22272);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv12_12[i] = convolution(i, relu_11, conv12_weight, conv12_bias, window, 8, 8, 1, false);
    });

    auto relu_13 = scratch.view(22528);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_13[i] = fmaxf(conv12_12[i], 0.f);
    });

    auto conv14_14 = scratch.view(22784);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv14_14[i] = convolution(i, relu_13, conv14_weight, conv14_bias, window, 8, 8, 1, false);
    });

    auto relu_15 = scratch.view(23040);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    auto conv16_16 = scratch.view(23296);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv16_16[i] = convolution(i, relu_15, conv16_weight, conv16_bias, window, 8, 8, 1, false);
    });

    auto relu_17 = scratch.view(23552);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_17[i] = fmaxf(conv16_16[i], 0.f);
    });

    auto pooled_18 = scratch.view(23808);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_18[i] = pool(i, relu_17, window, false);
    });

    auto conv19_19 = scratch.view(23872);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv19_19[i] = convolution(i, pooled_18, conv19_weight, conv19_bias, window, 8, 8, 1, false);
    });

    auto relu_20 = scratch.view(23936);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    auto conv21_21 = scratch.view(24000);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 8, 8, 1, false);
    });

    auto relu_22 = scratch.view(24064);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(conv21_21[i], 0.f);
    });

    auto conv23_23 = scratch.view(24128);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv23_23[i] = convolution(i, relu_22, conv23_weight, conv23_bias, window, 8, 8, 1, false);
    });

    auto relu_24 = scratch.view(24192);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_24[i] = fmaxf(conv23_23[i], 0.f);
    });

    auto conv25_25 = scratch.view(24256);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv25_25[i] = convolution(i, relu_24, conv25_weight, conv25_bias, window, 8, 8, 1, false);
    });

    auto relu_26 = scratch.view(24320);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_26[i] = fmaxf(conv25_25[i], 0.f);
    });

    auto pooled_27 = scratch.view(24384);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_27[i] = pool(i, relu_26, window, false);
    });

    auto conv28_28 = scratch.view(24400);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv28_28[i] = convolution(i, pooled_27, conv28_weight, conv28_bias, window, 8, 8, 1, false);
    });

    auto relu_29 = scratch.view(24416);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_29[i] = fmaxf(conv28_28[i], 0.f);
    });

    auto conv30_30 = scratch.view(24432);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv30_30[i] = convolution(i, relu_29, conv30_weight, conv30_bias, window, 8, 8, 1, false);
    });

    auto relu_31 = scratch.view(24448);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_31[i] = fmaxf(conv30_30[i], 0.f);
    });

    auto conv32_32 = scratch.view(24464);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv32_32[i] = convolution(i, relu_31, conv32_weight, conv32_bias, window, 8, 8, 1, false);
    });

    auto relu_33 = scratch.view(24480);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_33[i] = fmaxf(conv32_32[i], 0.f);
    });

    auto conv34_34 = scratch.view(24496);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv34_34[i] = convolution(i, relu_33, conv34_weight, conv34_bias, window, 8, 8, 1, false);
    });

    auto relu_35 = scratch.view(24512);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_35[i] = fmaxf(conv34_34[i], 0.f);
    });

    auto hidden_36 = scratch.view(24528);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = hidden_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_35[row * 8 + k] * hidden_weight[col * 8 + k];
        hidden_36[i] = sum;
    });

    auto relu_37 = scratch.view(24560);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_37[i] = fmaxf(hidden_36[i], 0.f);
    });

    auto classifier_38 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += relu_37[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_38[i] = sum;
    });
}
