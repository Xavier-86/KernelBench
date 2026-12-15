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
    auto conv7_weight = batch_view<const float>(inputs[7]);
    auto conv7_bias = batch_view<const float>(inputs[8]);
    auto conv9_weight = batch_view<const float>(inputs[9]);
    auto conv9_bias = batch_view<const float>(inputs[10]);
    auto conv13_weight = batch_view<const float>(inputs[11]);
    auto conv13_bias = batch_view<const float>(inputs[12]);
    auto conv15_weight = batch_view<const float>(inputs[13]);
    auto conv15_bias = batch_view<const float>(inputs[14]);
    auto conv18_weight = batch_view<const float>(inputs[15]);
    auto conv18_bias = batch_view<const float>(inputs[16]);
    auto conv20_weight = batch_view<const float>(inputs[17]);
    auto conv20_bias = batch_view<const float>(inputs[18]);
    auto classifier_weight = batch_view<const float>(inputs[19]);
    auto classifier_bias = batch_view<const float>(inputs[20]);

    BatchScratch scratch(60432, batch, stream);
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

    auto conv4_4 = scratch.view(16384);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 8, 8, 1, false);
    });

    auto residual_5 = scratch.view(20480);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_5[i] = relu_1[i] + conv4_4[i];
    });

    auto relu_6 = scratch.view(24576);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(residual_5[i], 0.f);
    });

    auto conv7_7 = scratch.view(28672);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 1, false);
    });

    auto relu_8 = scratch.view(32768);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(conv7_7[i], 0.f);
    });

    auto conv9_9 = scratch.view(36864);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 8, 1, false);
    });

    auto residual_10 = scratch.view(40960);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_10[i] = relu_6[i] + conv9_9[i];
    });

    auto relu_11 = scratch.view(45056);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(residual_10[i], 0.f);
    });

    auto pooled_12 = scratch.view(49152);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_12[i] = pool(i, relu_11, window, false);
    });

    auto conv13_13 = scratch.view(50176);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv13_13[i] = convolution(i, pooled_12, conv13_weight, conv13_bias, window, 8, 8, 1, false);
    });

    auto relu_14 = scratch.view(51200);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(conv13_13[i], 0.f);
    });

    auto conv15_15 = scratch.view(52224);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv15_15[i] = convolution(i, relu_14, conv15_weight, conv15_bias, window, 8, 8, 1, false);
    });

    auto residual_16 = scratch.view(53248);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_16[i] = pooled_12[i] + conv15_15[i];
    });

    auto relu_17 = scratch.view(54272);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_17[i] = fmaxf(residual_16[i], 0.f);
    });

    auto conv18_18 = scratch.view(55296);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv18_18[i] = convolution(i, relu_17, conv18_weight, conv18_bias, window, 8, 8, 1, false);
    });

    auto relu_19 = scratch.view(56320);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_19[i] = fmaxf(conv18_18[i], 0.f);
    });

    auto conv20_20 = scratch.view(57344);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv20_20[i] = convolution(i, relu_19, conv20_weight, conv20_bias, window, 8, 8, 1, false);
    });

    auto residual_21 = scratch.view(58368);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_21[i] = relu_17[i] + conv20_20[i];
    });

    auto relu_22 = scratch.view(59392);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(residual_21[i], 0.f);
    });

    auto pooled_23 = scratch.view(60416);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_23[i] = pool(i, relu_22, window, true);
    });

    auto classifier_24 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_23[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_24[i] = sum;
    });
}
