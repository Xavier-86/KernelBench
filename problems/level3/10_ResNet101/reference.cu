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
    auto conv6_weight = batch_view<const float>(inputs[7]);
    auto conv6_bias = batch_view<const float>(inputs[8]);
    auto conv9_weight = batch_view<const float>(inputs[9]);
    auto conv9_bias = batch_view<const float>(inputs[10]);
    auto conv11_weight = batch_view<const float>(inputs[11]);
    auto conv11_bias = batch_view<const float>(inputs[12]);
    auto conv13_weight = batch_view<const float>(inputs[13]);
    auto conv13_bias = batch_view<const float>(inputs[14]);
    auto conv17_weight = batch_view<const float>(inputs[15]);
    auto conv17_bias = batch_view<const float>(inputs[16]);
    auto conv19_weight = batch_view<const float>(inputs[17]);
    auto conv19_bias = batch_view<const float>(inputs[18]);
    auto conv21_weight = batch_view<const float>(inputs[19]);
    auto conv21_bias = batch_view<const float>(inputs[20]);
    auto conv24_weight = batch_view<const float>(inputs[21]);
    auto conv24_bias = batch_view<const float>(inputs[22]);
    auto conv26_weight = batch_view<const float>(inputs[23]);
    auto conv26_bias = batch_view<const float>(inputs[24]);
    auto conv28_weight = batch_view<const float>(inputs[25]);
    auto conv28_bias = batch_view<const float>(inputs[26]);
    auto conv32_weight = batch_view<const float>(inputs[27]);
    auto conv32_bias = batch_view<const float>(inputs[28]);
    auto conv34_weight = batch_view<const float>(inputs[29]);
    auto conv34_bias = batch_view<const float>(inputs[30]);
    auto conv36_weight = batch_view<const float>(inputs[31]);
    auto conv36_bias = batch_view<const float>(inputs[32]);
    auto conv39_weight = batch_view<const float>(inputs[33]);
    auto conv39_bias = batch_view<const float>(inputs[34]);
    auto conv41_weight = batch_view<const float>(inputs[35]);
    auto conv41_bias = batch_view<const float>(inputs[36]);
    auto conv43_weight = batch_view<const float>(inputs[37]);
    auto conv43_bias = batch_view<const float>(inputs[38]);
    auto conv47_weight = batch_view<const float>(inputs[39]);
    auto conv47_bias = batch_view<const float>(inputs[40]);
    auto conv49_weight = batch_view<const float>(inputs[41]);
    auto conv49_bias = batch_view<const float>(inputs[42]);
    auto conv51_weight = batch_view<const float>(inputs[43]);
    auto conv51_bias = batch_view<const float>(inputs[44]);
    auto conv54_weight = batch_view<const float>(inputs[45]);
    auto conv54_bias = batch_view<const float>(inputs[46]);
    auto conv56_weight = batch_view<const float>(inputs[47]);
    auto conv56_bias = batch_view<const float>(inputs[48]);
    auto conv58_weight = batch_view<const float>(inputs[49]);
    auto conv58_bias = batch_view<const float>(inputs[50]);
    auto classifier_weight = batch_view<const float>(inputs[51]);
    auto classifier_bias = batch_view<const float>(inputs[52]);

    BatchScratch scratch(63952, batch, stream);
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
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 4, 1, false);
    });

    auto relu_3 = scratch.view(10240);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    auto conv4_4 = scratch.view(12288);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 4, 4, 1, false);
    });

    auto relu_5 = scratch.view(14336);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    auto conv6_6 = scratch.view(16384);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 4, 8, 1, false);
    });

    auto residual_7 = scratch.view(20480);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_7[i] = relu_1[i] + conv6_6[i];
    });

    auto relu_8 = scratch.view(24576);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(residual_7[i], 0.f);
    });

    auto conv9_9 = scratch.view(28672);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 4, 1, false);
    });

    auto relu_10 = scratch.view(30720);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    auto conv11_11 = scratch.view(32768);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 4, 4, 1, false);
    });

    auto relu_12 = scratch.view(34816);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    auto conv13_13 = scratch.view(36864);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv13_13[i] = convolution(i, relu_12, conv13_weight, conv13_bias, window, 4, 8, 1, false);
    });

    auto residual_14 = scratch.view(40960);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_14[i] = relu_8[i] + conv13_13[i];
    });

    auto relu_15 = scratch.view(45056);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(residual_14[i], 0.f);
    });

    auto pooled_16 = scratch.view(49152);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_16[i] = pool(i, relu_15, window, false);
    });

    auto conv17_17 = scratch.view(50176);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv17_17[i] = convolution(i, pooled_16, conv17_weight, conv17_bias, window, 8, 4, 1, false);
    });

    auto relu_18 = scratch.view(50688);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(conv17_17[i], 0.f);
    });

    auto conv19_19 = scratch.view(51200);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 4, 4, 1, false);
    });

    auto relu_20 = scratch.view(51712);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    auto conv21_21 = scratch.view(52224);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 4, 8, 1, false);
    });

    auto residual_22 = scratch.view(53248);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_22[i] = pooled_16[i] + conv21_21[i];
    });

    auto relu_23 = scratch.view(54272);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_23[i] = fmaxf(residual_22[i], 0.f);
    });

    auto conv24_24 = scratch.view(55296);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv24_24[i] = convolution(i, relu_23, conv24_weight, conv24_bias, window, 8, 4, 1, false);
    });

    auto relu_25 = scratch.view(55808);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_25[i] = fmaxf(conv24_24[i], 0.f);
    });

    auto conv26_26 = scratch.view(56320);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv26_26[i] = convolution(i, relu_25, conv26_weight, conv26_bias, window, 4, 4, 1, false);
    });

    auto relu_27 = scratch.view(56832);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_27[i] = fmaxf(conv26_26[i], 0.f);
    });

    auto conv28_28 = scratch.view(57344);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv28_28[i] = convolution(i, relu_27, conv28_weight, conv28_bias, window, 4, 8, 1, false);
    });

    auto residual_29 = scratch.view(58368);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_29[i] = relu_23[i] + conv28_28[i];
    });

    auto relu_30 = scratch.view(59392);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_30[i] = fmaxf(residual_29[i], 0.f);
    });

    auto pooled_31 = scratch.view(60416);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_31[i] = pool(i, relu_30, window, false);
    });

    auto conv32_32 = scratch.view(60672);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv32_32[i] = convolution(i, pooled_31, conv32_weight, conv32_bias, window, 8, 4, 1, false);
    });

    auto relu_33 = scratch.view(60800);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        relu_33[i] = fmaxf(conv32_32[i], 0.f);
    });

    auto conv34_34 = scratch.view(60928);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv34_34[i] = convolution(i, relu_33, conv34_weight, conv34_bias, window, 4, 4, 1, false);
    });

    auto relu_35 = scratch.view(61056);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        relu_35[i] = fmaxf(conv34_34[i], 0.f);
    });

    auto conv36_36 = scratch.view(61184);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv36_36[i] = convolution(i, relu_35, conv36_weight, conv36_bias, window, 4, 8, 1, false);
    });

    auto residual_37 = scratch.view(61440);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        residual_37[i] = pooled_31[i] + conv36_36[i];
    });

    auto relu_38 = scratch.view(61696);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_38[i] = fmaxf(residual_37[i], 0.f);
    });

    auto conv39_39 = scratch.view(61952);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv39_39[i] = convolution(i, relu_38, conv39_weight, conv39_bias, window, 8, 4, 1, false);
    });

    auto relu_40 = scratch.view(62080);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        relu_40[i] = fmaxf(conv39_39[i], 0.f);
    });

    auto conv41_41 = scratch.view(62208);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv41_41[i] = convolution(i, relu_40, conv41_weight, conv41_bias, window, 4, 4, 1, false);
    });

    auto relu_42 = scratch.view(62336);
    batch.parallel_for(128, stream, [=] __device__ (int i) {
        relu_42[i] = fmaxf(conv41_41[i], 0.f);
    });

    auto conv43_43 = scratch.view(62464);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv43_43[i] = convolution(i, relu_42, conv43_weight, conv43_bias, window, 4, 8, 1, false);
    });

    auto residual_44 = scratch.view(62720);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        residual_44[i] = relu_38[i] + conv43_43[i];
    });

    auto relu_45 = scratch.view(62976);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_45[i] = fmaxf(residual_44[i], 0.f);
    });

    auto pooled_46 = scratch.view(63232);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_46[i] = pool(i, relu_45, window, false);
    });

    auto conv47_47 = scratch.view(63296);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv47_47[i] = convolution(i, pooled_46, conv47_weight, conv47_bias, window, 8, 4, 1, false);
    });

    auto relu_48 = scratch.view(63328);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_48[i] = fmaxf(conv47_47[i], 0.f);
    });

    auto conv49_49 = scratch.view(63360);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv49_49[i] = convolution(i, relu_48, conv49_weight, conv49_bias, window, 4, 4, 1, false);
    });

    auto relu_50 = scratch.view(63392);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_50[i] = fmaxf(conv49_49[i], 0.f);
    });

    auto conv51_51 = scratch.view(63424);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv51_51[i] = convolution(i, relu_50, conv51_weight, conv51_bias, window, 4, 8, 1, false);
    });

    auto residual_52 = scratch.view(63488);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        residual_52[i] = pooled_46[i] + conv51_51[i];
    });

    auto relu_53 = scratch.view(63552);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_53[i] = fmaxf(residual_52[i], 0.f);
    });

    auto conv54_54 = scratch.view(63616);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv54_54[i] = convolution(i, relu_53, conv54_weight, conv54_bias, window, 8, 4, 1, false);
    });

    auto relu_55 = scratch.view(63648);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_55[i] = fmaxf(conv54_54[i], 0.f);
    });

    auto conv56_56 = scratch.view(63680);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv56_56[i] = convolution(i, relu_55, conv56_weight, conv56_bias, window, 4, 4, 1, false);
    });

    auto relu_57 = scratch.view(63712);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_57[i] = fmaxf(conv56_56[i], 0.f);
    });

    auto conv58_58 = scratch.view(63744);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv58_58[i] = convolution(i, relu_57, conv58_weight, conv58_bias, window, 4, 8, 1, false);
    });

    auto residual_59 = scratch.view(63808);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        residual_59[i] = relu_53[i] + conv58_58[i];
    });

    auto relu_60 = scratch.view(63872);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_60[i] = fmaxf(residual_59[i], 0.f);
    });

    auto pooled_61 = scratch.view(63936);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_61[i] = pool(i, relu_60, window, true);
    });

    auto classifier_62 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_61[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_62[i] = sum;
    });
}
