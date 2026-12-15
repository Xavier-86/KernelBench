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
    auto hidden_weight = batch_view<const float>(inputs[27]);
    auto hidden_bias = batch_view<const float>(inputs[28]);
    auto classifier_weight = batch_view<const float>(inputs[29]);
    auto classifier_bias = batch_view<const float>(inputs[30]);

    BatchScratch scratch(23920, batch, stream);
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

    auto pooled_16 = scratch.view(23296);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_16[i] = pool(i, relu_15, window, false);
    });

    auto conv17_17 = scratch.view(23360);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv17_17[i] = convolution(i, pooled_16, conv17_weight, conv17_bias, window, 8, 8, 1, false);
    });

    auto relu_18 = scratch.view(23424);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(conv17_17[i], 0.f);
    });

    auto conv19_19 = scratch.view(23488);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 8, 8, 1, false);
    });

    auto relu_20 = scratch.view(23552);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    auto conv21_21 = scratch.view(23616);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 2, 2}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 8, 8, 1, false);
    });

    auto relu_22 = scratch.view(23680);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(conv21_21[i], 0.f);
    });

    auto pooled_23 = scratch.view(23744);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 2, 2}, {1, 1, 1}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_23[i] = pool(i, relu_22, window, false);
    });

    auto conv24_24 = scratch.view(23760);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv24_24[i] = convolution(i, pooled_23, conv24_weight, conv24_bias, window, 8, 8, 1, false);
    });

    auto relu_25 = scratch.view(23776);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_25[i] = fmaxf(conv24_24[i], 0.f);
    });

    auto conv26_26 = scratch.view(23792);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv26_26[i] = convolution(i, relu_25, conv26_weight, conv26_bias, window, 8, 8, 1, false);
    });

    auto relu_27 = scratch.view(23808);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_27[i] = fmaxf(conv26_26[i], 0.f);
    });

    auto conv28_28 = scratch.view(23824);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 1, 1}, {1, 1, 1}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv28_28[i] = convolution(i, relu_27, conv28_weight, conv28_bias, window, 8, 8, 1, false);
    });

    auto relu_29 = scratch.view(23840);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        relu_29[i] = fmaxf(conv28_28[i], 0.f);
    });

    auto hidden_30 = scratch.view(23856);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = hidden_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_29[row * 8 + k] * hidden_weight[col * 8 + k];
        hidden_30[i] = sum;
    });

    auto relu_31 = scratch.view(23888);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_31[i] = fmaxf(hidden_30[i], 0.f);
    });

    auto classifier_32 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += relu_31[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_32[i] = sum;
    });
}
