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
    auto conv15_weight = batch_view<const float>(inputs[15]);
    auto conv15_bias = batch_view<const float>(inputs[16]);
    auto conv17_weight = batch_view<const float>(inputs[17]);
    auto conv17_bias = batch_view<const float>(inputs[18]);
    auto conv19_weight = batch_view<const float>(inputs[19]);
    auto conv19_bias = batch_view<const float>(inputs[20]);
    auto classifier_weight = batch_view<const float>(inputs[21]);
    auto classifier_bias = batch_view<const float>(inputs[22]);

    BatchScratch scratch(70672, batch, stream);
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

    auto relu_3 = scratch.view(16384);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    auto conv4_4 = scratch.view(24576);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
    });

    auto relu_5 = scratch.view(32768);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    auto conv6_6 = scratch.view(40960);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 16, 8, 1, false);
    });

    auto residual_7 = scratch.view(45056);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_7[i] = relu_1[i] + conv6_6[i];
    });

    auto pooled_8 = scratch.view(49152);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_8[i] = pool(i, residual_7, window, false);
    });

    auto conv9_9 = scratch.view(50176);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv9_9[i] = convolution(i, pooled_8, conv9_weight, conv9_bias, window, 8, 16, 1, false);
    });

    auto relu_10 = scratch.view(52224);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    auto conv11_11 = scratch.view(54272);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 16, 16, 16, false);
    });

    auto relu_12 = scratch.view(56320);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    auto conv13_13 = scratch.view(58368);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv13_13[i] = convolution(i, relu_12, conv13_weight, conv13_bias, window, 16, 8, 1, false);
    });

    auto residual_14 = scratch.view(59392);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_14[i] = pooled_8[i] + conv13_13[i];
    });

    auto conv15_15 = scratch.view(60416);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv15_15[i] = convolution(i, residual_14, conv15_weight, conv15_bias, window, 8, 16, 1, false);
    });

    auto relu_16 = scratch.view(62464);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_16[i] = fmaxf(conv15_15[i], 0.f);
    });

    auto conv17_17 = scratch.view(64512);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv17_17[i] = convolution(i, relu_16, conv17_weight, conv17_bias, window, 16, 16, 16, false);
    });

    auto relu_18 = scratch.view(66560);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(conv17_17[i], 0.f);
    });

    auto conv19_19 = scratch.view(68608);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv19_19[i] = convolution(i, relu_18, conv19_weight, conv19_bias, window, 16, 8, 1, false);
    });

    auto residual_20 = scratch.view(69632);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_20[i] = residual_14[i] + conv19_19[i];
    });

    auto pooled_21 = scratch.view(70656);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_21[i] = pool(i, residual_20, window, true);
    });

    auto classifier_22 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_21[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_22[i] = sum;
    });
}
