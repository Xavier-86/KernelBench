#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto conv2_weight = batch_view<const float>(inputs[3]);
    auto conv2_bias = batch_view<const float>(inputs[4]);
    auto conv4_weight = batch_view<const float>(inputs[5]);
    auto conv4_bias = batch_view<const float>(inputs[6]);
    auto shrink7_weight = batch_view<const float>(inputs[7]);
    auto shrink7_bias = batch_view<const float>(inputs[8]);
    auto expand9_weight = batch_view<const float>(inputs[9]);
    auto expand9_bias = batch_view<const float>(inputs[10]);
    auto conv11_weight = batch_view<const float>(inputs[11]);
    auto conv11_bias = batch_view<const float>(inputs[12]);
    auto conv14_weight = batch_view<const float>(inputs[13]);
    auto conv14_bias = batch_view<const float>(inputs[14]);
    auto conv16_weight = batch_view<const float>(inputs[15]);
    auto conv16_bias = batch_view<const float>(inputs[16]);
    auto shrink19_weight = batch_view<const float>(inputs[17]);
    auto shrink19_bias = batch_view<const float>(inputs[18]);
    auto expand21_weight = batch_view<const float>(inputs[19]);
    auto expand21_bias = batch_view<const float>(inputs[20]);
    auto conv23_weight = batch_view<const float>(inputs[21]);
    auto conv23_bias = batch_view<const float>(inputs[22]);
    auto conv25_weight = batch_view<const float>(inputs[23]);
    auto conv25_bias = batch_view<const float>(inputs[24]);
    auto conv27_weight = batch_view<const float>(inputs[25]);
    auto conv27_bias = batch_view<const float>(inputs[26]);
    auto shrink30_weight = batch_view<const float>(inputs[27]);
    auto shrink30_bias = batch_view<const float>(inputs[28]);
    auto expand32_weight = batch_view<const float>(inputs[29]);
    auto expand32_bias = batch_view<const float>(inputs[30]);
    auto conv34_weight = batch_view<const float>(inputs[31]);
    auto conv34_bias = batch_view<const float>(inputs[32]);
    auto conv36_weight = batch_view<const float>(inputs[33]);
    auto conv36_bias = batch_view<const float>(inputs[34]);
    auto conv38_weight = batch_view<const float>(inputs[35]);
    auto conv38_bias = batch_view<const float>(inputs[36]);
    auto shrink41_weight = batch_view<const float>(inputs[37]);
    auto shrink41_bias = batch_view<const float>(inputs[38]);
    auto expand43_weight = batch_view<const float>(inputs[39]);
    auto expand43_bias = batch_view<const float>(inputs[40]);
    auto conv45_weight = batch_view<const float>(inputs[41]);
    auto conv45_bias = batch_view<const float>(inputs[42]);
    auto classifier_weight = batch_view<const float>(inputs[43]);
    auto classifier_bias = batch_view<const float>(inputs[44]);

    BatchScratch scratch(95568, batch, stream);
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
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 16, 1, false);
    });

    auto silu_3 = scratch.view(16384);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        silu_3[i] = conv2_2[i] * sigmoid(conv2_2[i]);
    });

    auto conv4_4 = scratch.view(24576);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, silu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
    });

    auto silu_5 = scratch.view(32768);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        silu_5[i] = conv4_4[i] * sigmoid(conv4_4[i]);
    });

    auto pooled_6 = scratch.view(40960);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 1, 1}, {1, 16, 16},
                      {1, 16, 16}, {0, 0, 0}, {1, 1, 1}};
        pooled_6[i] = pool(i, silu_5, window, true);
    });

    auto shrink7_7 = scratch.view(40992);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink7_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_6[row * 16 + k] * shrink7_weight[col * 16 + k];
        shrink7_7[i] = sum;
    });

    auto silu_8 = scratch.view(41000);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        silu_8[i] = shrink7_7[i] * sigmoid(shrink7_7[i]);
    });

    auto expand9_9 = scratch.view(41008);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand9_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_8[row * 4 + k] * expand9_weight[col * 4 + k];
        expand9_9[i] = sum;
    });

    auto gated_10 = scratch.view(41040);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        gated_10[i] = silu_5[i] * sigmoid(expand9_9[i / 256]);
    });

    auto conv11_11 = scratch.view(49232);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, gated_10, conv11_weight, conv11_bias, window, 16, 8, 1, false);
    });

    auto residual_12 = scratch.view(53328);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_12[i] = relu_1[i] + conv11_11[i];
    });

    auto pooled_13 = scratch.view(57424);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_13[i] = pool(i, residual_12, window, false);
    });

    auto conv14_14 = scratch.view(58448);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv14_14[i] = convolution(i, pooled_13, conv14_weight, conv14_bias, window, 8, 16, 1, false);
    });

    auto silu_15 = scratch.view(60496);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        silu_15[i] = conv14_14[i] * sigmoid(conv14_14[i]);
    });

    auto conv16_16 = scratch.view(62544);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv16_16[i] = convolution(i, silu_15, conv16_weight, conv16_bias, window, 16, 16, 16, false);
    });

    auto silu_17 = scratch.view(64592);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        silu_17[i] = conv16_16[i] * sigmoid(conv16_16[i]);
    });

    auto pooled_18 = scratch.view(66640);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_18[i] = pool(i, silu_17, window, true);
    });

    auto shrink19_19 = scratch.view(66672);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink19_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_18[row * 16 + k] * shrink19_weight[col * 16 + k];
        shrink19_19[i] = sum;
    });

    auto silu_20 = scratch.view(66680);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        silu_20[i] = shrink19_19[i] * sigmoid(shrink19_19[i]);
    });

    auto expand21_21 = scratch.view(66688);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand21_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_20[row * 4 + k] * expand21_weight[col * 4 + k];
        expand21_21[i] = sum;
    });

    auto gated_22 = scratch.view(66720);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gated_22[i] = silu_17[i] * sigmoid(expand21_21[i / 64]);
    });

    auto conv23_23 = scratch.view(68768);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv23_23[i] = convolution(i, gated_22, conv23_weight, conv23_bias, window, 16, 8, 1, false);
    });

    auto residual_24 = scratch.view(69792);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_24[i] = pooled_13[i] + conv23_23[i];
    });

    auto conv25_25 = scratch.view(70816);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv25_25[i] = convolution(i, residual_24, conv25_weight, conv25_bias, window, 8, 16, 1, false);
    });

    auto silu_26 = scratch.view(72864);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        silu_26[i] = conv25_25[i] * sigmoid(conv25_25[i]);
    });

    auto conv27_27 = scratch.view(74912);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv27_27[i] = convolution(i, silu_26, conv27_weight, conv27_bias, window, 16, 16, 16, false);
    });

    auto silu_28 = scratch.view(76960);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        silu_28[i] = conv27_27[i] * sigmoid(conv27_27[i]);
    });

    auto pooled_29 = scratch.view(79008);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_29[i] = pool(i, silu_28, window, true);
    });

    auto shrink30_30 = scratch.view(79040);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink30_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_29[row * 16 + k] * shrink30_weight[col * 16 + k];
        shrink30_30[i] = sum;
    });

    auto silu_31 = scratch.view(79048);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        silu_31[i] = shrink30_30[i] * sigmoid(shrink30_30[i]);
    });

    auto expand32_32 = scratch.view(79056);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand32_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_31[row * 4 + k] * expand32_weight[col * 4 + k];
        expand32_32[i] = sum;
    });

    auto gated_33 = scratch.view(79088);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gated_33[i] = silu_28[i] * sigmoid(expand32_32[i / 64]);
    });

    auto conv34_34 = scratch.view(81136);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv34_34[i] = convolution(i, gated_33, conv34_weight, conv34_bias, window, 16, 8, 1, false);
    });

    auto residual_35 = scratch.view(82160);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_35[i] = residual_24[i] + conv34_34[i];
    });

    auto conv36_36 = scratch.view(83184);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv36_36[i] = convolution(i, residual_35, conv36_weight, conv36_bias, window, 8, 16, 1, false);
    });

    auto silu_37 = scratch.view(85232);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        silu_37[i] = conv36_36[i] * sigmoid(conv36_36[i]);
    });

    auto conv38_38 = scratch.view(87280);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv38_38[i] = convolution(i, silu_37, conv38_weight, conv38_bias, window, 16, 16, 16, false);
    });

    auto silu_39 = scratch.view(89328);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        silu_39[i] = conv38_38[i] * sigmoid(conv38_38[i]);
    });

    auto pooled_40 = scratch.view(91376);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_40[i] = pool(i, silu_39, window, true);
    });

    auto shrink41_41 = scratch.view(91408);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink41_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_40[row * 16 + k] * shrink41_weight[col * 16 + k];
        shrink41_41[i] = sum;
    });

    auto silu_42 = scratch.view(91416);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        silu_42[i] = shrink41_41[i] * sigmoid(shrink41_41[i]);
    });

    auto expand43_43 = scratch.view(91424);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand43_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_42[row * 4 + k] * expand43_weight[col * 4 + k];
        expand43_43[i] = sum;
    });

    auto gated_44 = scratch.view(91456);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gated_44[i] = silu_39[i] * sigmoid(expand43_43[i / 64]);
    });

    auto conv45_45 = scratch.view(93504);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv45_45[i] = convolution(i, gated_44, conv45_weight, conv45_bias, window, 16, 8, 1, false);
    });

    auto residual_46 = scratch.view(94528);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_46[i] = residual_35[i] + conv45_45[i];
    });

    auto pooled_47 = scratch.view(95552);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_47[i] = pool(i, residual_46, window, true);
    });

    auto classifier_48 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_47[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_48[i] = sum;
    });
}
