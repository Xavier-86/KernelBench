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
    auto conv11_weight = batch_view<const float>(inputs[9]);
    auto conv11_bias = batch_view<const float>(inputs[10]);
    auto conv14_weight = batch_view<const float>(inputs[11]);
    auto conv14_bias = batch_view<const float>(inputs[12]);
    auto conv16_weight = batch_view<const float>(inputs[13]);
    auto conv16_bias = batch_view<const float>(inputs[14]);
    auto classifier_weight = batch_view<const float>(inputs[15]);
    auto classifier_bias = batch_view<const float>(inputs[16]);

    BatchScratch scratch(50192, batch, stream);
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
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 2, false);
    });

    auto relu_3 = scratch.view(12288);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    auto shuffled_4 = scratch.view(16384);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int channel = (i / 256) % 8;
        int source = (channel % 2) * 4 + channel / 2;
        shuffled_4[i] = relu_3[i + (source - channel) * 256];
    });

    auto conv5_5 = scratch.view(20480);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, shuffled_4, conv5_weight, conv5_bias, window, 8, 8, 8, false);
    });

    auto relu_6 = scratch.view(24576);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    auto conv7_7 = scratch.view(28672);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 2, false);
    });

    auto residual_8 = scratch.view(32768);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_8[i] = relu_1[i] + conv7_7[i];
    });

    auto relu_9 = scratch.view(36864);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(residual_8[i], 0.f);
    });

    auto pooled_10 = scratch.view(40960);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_10[i] = pool(i, relu_9, window, false);
    });

    auto conv11_11 = scratch.view(41984);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, pooled_10, conv11_weight, conv11_bias, window, 8, 8, 2, false);
    });

    auto relu_12 = scratch.view(43008);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    auto shuffled_13 = scratch.view(44032);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int channel = (i / 64) % 8;
        int source = (channel % 2) * 4 + channel / 2;
        shuffled_13[i] = relu_12[i + (source - channel) * 64];
    });

    auto conv14_14 = scratch.view(45056);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv14_14[i] = convolution(i, shuffled_13, conv14_weight, conv14_bias, window, 8, 8, 8, false);
    });

    auto relu_15 = scratch.view(46080);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    auto conv16_16 = scratch.view(47104);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv16_16[i] = convolution(i, relu_15, conv16_weight, conv16_bias, window, 8, 8, 2, false);
    });

    auto residual_17 = scratch.view(48128);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_17[i] = pooled_10[i] + conv16_16[i];
    });

    auto relu_18 = scratch.view(49152);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_18[i] = fmaxf(residual_17[i], 0.f);
    });

    auto pooled_19 = scratch.view(50176);
    batch.parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_19[i] = pool(i, relu_18, window, true);
    });

    auto classifier_20 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_19[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_20[i] = sum;
    });
}
