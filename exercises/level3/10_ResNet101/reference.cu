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
    const auto* conv32_weight = inputs[27].fp32();
    const auto* conv32_bias = inputs[28].fp32();
    const auto* conv34_weight = inputs[29].fp32();
    const auto* conv34_bias = inputs[30].fp32();
    const auto* conv36_weight = inputs[31].fp32();
    const auto* conv36_bias = inputs[32].fp32();
    const auto* conv39_weight = inputs[33].fp32();
    const auto* conv39_bias = inputs[34].fp32();
    const auto* conv41_weight = inputs[35].fp32();
    const auto* conv41_bias = inputs[36].fp32();
    const auto* conv43_weight = inputs[37].fp32();
    const auto* conv43_bias = inputs[38].fp32();
    const auto* conv47_weight = inputs[39].fp32();
    const auto* conv47_bias = inputs[40].fp32();
    const auto* conv49_weight = inputs[41].fp32();
    const auto* conv49_bias = inputs[42].fp32();
    const auto* conv51_weight = inputs[43].fp32();
    const auto* conv51_bias = inputs[44].fp32();
    const auto* conv54_weight = inputs[45].fp32();
    const auto* conv54_bias = inputs[46].fp32();
    const auto* conv56_weight = inputs[47].fp32();
    const auto* conv56_bias = inputs[48].fp32();
    const auto* conv58_weight = inputs[49].fp32();
    const auto* conv58_bias = inputs[50].fp32();
    const auto* classifier_weight = inputs[51].fp32();
    const auto* classifier_bias = inputs[52].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 63952 * sizeof(float), stream) != cudaSuccess) return;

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
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 4, 1, false);
    });

    float* relu_3 = scratch + 10240;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    float* conv4_4 = scratch + 12288;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 4, 4, 1, false);
    });

    float* relu_5 = scratch + 14336;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    float* conv6_6 = scratch + 16384;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 4, 8, 1, false);
    });

    float* residual_7 = scratch + 20480;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_7[i] = relu_1[i] + conv6_6[i];
    });

    float* relu_8 = scratch + 24576;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(residual_7[i], 0.f);
    });

    float* conv9_9 = scratch + 28672;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 4, 1, false);
    });

    float* relu_10 = scratch + 30720;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    float* conv11_11 = scratch + 32768;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 4, 4, 1, false);
    });

    float* relu_12 = scratch + 34816;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    float* conv13_13 = scratch + 36864;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv13_13[i] = convolution(i, relu_12, conv13_weight, conv13_bias, window, 4, 8, 1, false);
    });

    float* residual_14 = scratch + 40960;
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_14[i] = relu_8[i] + conv13_13[i];
    });

    float* relu_15 = scratch + 45056;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(residual_14[i], 0.f);
    });

    float* pooled_16 = scratch + 49152;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_16[i] = pool(i, relu_15, window, false);
    });

    float* conv17_17 = scratch + 50176;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv17_17[i] = convolution(i, pooled_16, conv17_weight, conv17_bias, window, 8, 4, 1, false);
    });

    float* relu_18 = scratch + 50688;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(conv17_17[i], 0.f);
    });

    float* conv19_19 = scratch + 51200;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 4, 4, 1, false);
    });

    float* relu_20 = scratch + 51712;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    float* conv21_21 = scratch + 52224;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 4, 8, 1, false);
    });

    float* residual_22 = scratch + 53248;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_22[i] = pooled_16[i] + conv21_21[i];
    });

    float* relu_23 = scratch + 54272;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_23[i] = fmaxf(residual_22[i], 0.f);
    });

    float* conv24_24 = scratch + 55296;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv24_24[i] = convolution(i, relu_23, conv24_weight, conv24_bias, window, 8, 4, 1, false);
    });

    float* relu_25 = scratch + 55808;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_25[i] = fmaxf(conv24_24[i], 0.f);
    });

    float* conv26_26 = scratch + 56320;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv26_26[i] = convolution(i, relu_25, conv26_weight, conv26_bias, window, 4, 4, 1, false);
    });

    float* relu_27 = scratch + 56832;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_27[i] = fmaxf(conv26_26[i], 0.f);
    });

    float* conv28_28 = scratch + 57344;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv28_28[i] = convolution(i, relu_27, conv28_weight, conv28_bias, window, 4, 8, 1, false);
    });

    float* residual_29 = scratch + 58368;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_29[i] = relu_23[i] + conv28_28[i];
    });

    float* relu_30 = scratch + 59392;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_30[i] = fmaxf(residual_29[i], 0.f);
    });

    float* pooled_31 = scratch + 60416;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_31[i] = pool(i, relu_30, window, false);
    });

    float* conv32_32 = scratch + 60672;
    parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv32_32[i] = convolution(i, pooled_31, conv32_weight, conv32_bias, window, 8, 4, 1, false);
    });

    float* relu_33 = scratch + 60800;
    parallel_for(128, stream, [=] __device__ (int i) {
        relu_33[i] = fmaxf(conv32_32[i], 0.f);
    });

    float* conv34_34 = scratch + 60928;
    parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv34_34[i] = convolution(i, relu_33, conv34_weight, conv34_bias, window, 4, 4, 1, false);
    });

    float* relu_35 = scratch + 61056;
    parallel_for(128, stream, [=] __device__ (int i) {
        relu_35[i] = fmaxf(conv34_34[i], 0.f);
    });

    float* conv36_36 = scratch + 61184;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv36_36[i] = convolution(i, relu_35, conv36_weight, conv36_bias, window, 4, 8, 1, false);
    });

    float* residual_37 = scratch + 61440;
    parallel_for(256, stream, [=] __device__ (int i) {
        residual_37[i] = pooled_31[i] + conv36_36[i];
    });

    float* relu_38 = scratch + 61696;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_38[i] = fmaxf(residual_37[i], 0.f);
    });

    float* conv39_39 = scratch + 61952;
    parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv39_39[i] = convolution(i, relu_38, conv39_weight, conv39_bias, window, 8, 4, 1, false);
    });

    float* relu_40 = scratch + 62080;
    parallel_for(128, stream, [=] __device__ (int i) {
        relu_40[i] = fmaxf(conv39_39[i], 0.f);
    });

    float* conv41_41 = scratch + 62208;
    parallel_for(128, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv41_41[i] = convolution(i, relu_40, conv41_weight, conv41_bias, window, 4, 4, 1, false);
    });

    float* relu_42 = scratch + 62336;
    parallel_for(128, stream, [=] __device__ (int i) {
        relu_42[i] = fmaxf(conv41_41[i], 0.f);
    });

    float* conv43_43 = scratch + 62464;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv43_43[i] = convolution(i, relu_42, conv43_weight, conv43_bias, window, 4, 8, 1, false);
    });

    float* residual_44 = scratch + 62720;
    parallel_for(256, stream, [=] __device__ (int i) {
        residual_44[i] = relu_38[i] + conv43_43[i];
    });

    float* relu_45 = scratch + 62976;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_45[i] = fmaxf(residual_44[i], 0.f);
    });

    float* pooled_46 = scratch + 63232;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_46[i] = pool(i, relu_45, window, false);
    });

    float* conv47_47 = scratch + 63296;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv47_47[i] = convolution(i, pooled_46, conv47_weight, conv47_bias, window, 8, 4, 1, false);
    });

    float* relu_48 = scratch + 63328;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_48[i] = fmaxf(conv47_47[i], 0.f);
    });

    float* conv49_49 = scratch + 63360;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv49_49[i] = convolution(i, relu_48, conv49_weight, conv49_bias, window, 4, 4, 1, false);
    });

    float* relu_50 = scratch + 63392;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_50[i] = fmaxf(conv49_49[i], 0.f);
    });

    float* conv51_51 = scratch + 63424;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv51_51[i] = convolution(i, relu_50, conv51_weight, conv51_bias, window, 4, 8, 1, false);
    });

    float* residual_52 = scratch + 63488;
    parallel_for(64, stream, [=] __device__ (int i) {
        residual_52[i] = pooled_46[i] + conv51_51[i];
    });

    float* relu_53 = scratch + 63552;
    parallel_for(64, stream, [=] __device__ (int i) {
        relu_53[i] = fmaxf(residual_52[i], 0.f);
    });

    float* conv54_54 = scratch + 63616;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv54_54[i] = convolution(i, relu_53, conv54_weight, conv54_bias, window, 8, 4, 1, false);
    });

    float* relu_55 = scratch + 63648;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_55[i] = fmaxf(conv54_54[i], 0.f);
    });

    float* conv56_56 = scratch + 63680;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv56_56[i] = convolution(i, relu_55, conv56_weight, conv56_bias, window, 4, 4, 1, false);
    });

    float* relu_57 = scratch + 63712;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_57[i] = fmaxf(conv56_56[i], 0.f);
    });

    float* conv58_58 = scratch + 63744;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv58_58[i] = convolution(i, relu_57, conv58_weight, conv58_bias, window, 4, 8, 1, false);
    });

    float* residual_59 = scratch + 63808;
    parallel_for(64, stream, [=] __device__ (int i) {
        residual_59[i] = relu_53[i] + conv58_58[i];
    });

    float* relu_60 = scratch + 63872;
    parallel_for(64, stream, [=] __device__ (int i) {
        relu_60[i] = fmaxf(residual_59[i], 0.f);
    });

    float* pooled_61 = scratch + 63936;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_61[i] = pool(i, relu_60, window, true);
    });

    float* classifier_62 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_61[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_62[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
