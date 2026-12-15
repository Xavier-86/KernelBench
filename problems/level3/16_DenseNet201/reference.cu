#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto conv3_weight = batch_view<const float>(inputs[3]);
    auto conv3_bias = batch_view<const float>(inputs[4]);
    auto conv6_weight = batch_view<const float>(inputs[5]);
    auto conv6_bias = batch_view<const float>(inputs[6]);
    auto conv9_weight = batch_view<const float>(inputs[7]);
    auto conv9_bias = batch_view<const float>(inputs[8]);
    auto conv11_weight = batch_view<const float>(inputs[9]);
    auto conv11_bias = batch_view<const float>(inputs[10]);
    auto conv15_weight = batch_view<const float>(inputs[11]);
    auto conv15_bias = batch_view<const float>(inputs[12]);
    auto conv18_weight = batch_view<const float>(inputs[13]);
    auto conv18_bias = batch_view<const float>(inputs[14]);
    auto conv21_weight = batch_view<const float>(inputs[15]);
    auto conv21_bias = batch_view<const float>(inputs[16]);
    auto conv24_weight = batch_view<const float>(inputs[17]);
    auto conv24_bias = batch_view<const float>(inputs[18]);
    auto conv27_weight = batch_view<const float>(inputs[19]);
    auto conv27_bias = batch_view<const float>(inputs[20]);
    auto classifier_weight = batch_view<const float>(inputs[21]);
    auto classifier_bias = batch_view<const float>(inputs[22]);

    BatchScratch scratch(92216, batch, stream);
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

    auto relu_2 = scratch.view(8192);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_2[i] = fmaxf(relu_1[i], 0.f);
    });

    auto conv3_3 = scratch.view(12288);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv3_3[i] = convolution(i, relu_2, conv3_weight, conv3_bias, window, 8, 4, 1, false);
    });

    auto concat_4 = scratch.view(14336);
    batch.parallel_for(6144, stream, [=] __device__ (int i) {
        int batch = i / 3072, offset = i % 3072;
        concat_4[i] = offset < 2048 ? relu_1[batch * 2048 + offset] : conv3_3[batch * 1024 + offset - 2048];
    });

    auto relu_5 = scratch.view(20480);
    batch.parallel_for(6144, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(concat_4[i], 0.f);
    });

    auto conv6_6 = scratch.view(26624);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 12, 4, 1, false);
    });

    auto concat_7 = scratch.view(28672);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_7[i] = offset < 3072 ? concat_4[batch * 3072 + offset] : conv6_6[batch * 1024 + offset - 3072];
    });

    auto relu_8 = scratch.view(36864);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(concat_7[i], 0.f);
    });

    auto conv9_9 = scratch.view(45056);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 16, 4, 1, false);
    });

    auto concat_10 = scratch.view(47104);
    batch.parallel_for(10240, stream, [=] __device__ (int i) {
        int batch = i / 5120, offset = i % 5120;
        concat_10[i] = offset < 4096 ? concat_7[batch * 4096 + offset] : conv9_9[batch * 1024 + offset - 4096];
    });

    auto conv11_11 = scratch.view(57344);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, concat_10, conv11_weight, conv11_bias, window, 20, 8, 1, false);
    });

    auto relu_12 = scratch.view(61440);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    auto pooled_13 = scratch.view(65536);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_13[i] = pool(i, relu_12, window, true);
    });

    auto relu_14 = scratch.view(66560);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(pooled_13[i], 0.f);
    });

    auto conv15_15 = scratch.view(67584);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv15_15[i] = convolution(i, relu_14, conv15_weight, conv15_bias, window, 8, 4, 1, false);
    });

    auto concat_16 = scratch.view(68096);
    batch.parallel_for(1536, stream, [=] __device__ (int i) {
        int batch = i / 768, offset = i % 768;
        concat_16[i] = offset < 512 ? pooled_13[batch * 512 + offset] : conv15_15[batch * 256 + offset - 512];
    });

    auto relu_17 = scratch.view(69632);
    batch.parallel_for(1536, stream, [=] __device__ (int i) {
        relu_17[i] = fmaxf(concat_16[i], 0.f);
    });

    auto conv18_18 = scratch.view(71168);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv18_18[i] = convolution(i, relu_17, conv18_weight, conv18_bias, window, 12, 4, 1, false);
    });

    auto concat_19 = scratch.view(71680);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int batch = i / 1024, offset = i % 1024;
        concat_19[i] = offset < 768 ? concat_16[batch * 768 + offset] : conv18_18[batch * 256 + offset - 768];
    });

    auto relu_20 = scratch.view(73728);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(concat_19[i], 0.f);
    });

    auto conv21_21 = scratch.view(75776);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 16, 4, 1, false);
    });

    auto concat_22 = scratch.view(76288);
    batch.parallel_for(2560, stream, [=] __device__ (int i) {
        int batch = i / 1280, offset = i % 1280;
        concat_22[i] = offset < 1024 ? concat_19[batch * 1024 + offset] : conv21_21[batch * 256 + offset - 1024];
    });

    auto relu_23 = scratch.view(78848);
    batch.parallel_for(2560, stream, [=] __device__ (int i) {
        relu_23[i] = fmaxf(concat_22[i], 0.f);
    });

    auto conv24_24 = scratch.view(81408);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv24_24[i] = convolution(i, relu_23, conv24_weight, conv24_bias, window, 20, 4, 1, false);
    });

    auto concat_25 = scratch.view(81920);
    batch.parallel_for(3072, stream, [=] __device__ (int i) {
        int batch = i / 1536, offset = i % 1536;
        concat_25[i] = offset < 1280 ? concat_22[batch * 1280 + offset] : conv24_24[batch * 256 + offset - 1280];
    });

    auto relu_26 = scratch.view(84992);
    batch.parallel_for(3072, stream, [=] __device__ (int i) {
        relu_26[i] = fmaxf(concat_25[i], 0.f);
    });

    auto conv27_27 = scratch.view(88064);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv27_27[i] = convolution(i, relu_26, conv27_weight, conv27_bias, window, 24, 4, 1, false);
    });

    auto concat_28 = scratch.view(88576);
    batch.parallel_for(3584, stream, [=] __device__ (int i) {
        int batch = i / 1792, offset = i % 1792;
        concat_28[i] = offset < 1536 ? concat_25[batch * 1536 + offset] : conv27_27[batch * 256 + offset - 1536];
    });

    auto pooled_29 = scratch.view(92160);
    batch.parallel_for(56, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_29[i] = pool(i, concat_28, window, true);
    });

    auto classifier_30 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 28; ++k)
            sum += pooled_29[row * 28 + k] * classifier_weight[col * 28 + k];
        classifier_30[i] = sum;
    });
}
