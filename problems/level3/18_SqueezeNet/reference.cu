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
    auto conv10_weight = batch_view<const float>(inputs[9]);
    auto conv10_bias = batch_view<const float>(inputs[10]);
    auto conv12_weight = batch_view<const float>(inputs[11]);
    auto conv12_bias = batch_view<const float>(inputs[12]);
    auto conv14_weight = batch_view<const float>(inputs[13]);
    auto conv14_bias = batch_view<const float>(inputs[14]);
    auto classifier_weight = batch_view<const float>(inputs[15]);
    auto classifier_bias = batch_view<const float>(inputs[16]);

    BatchScratch scratch(46112, batch, stream);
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
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 4, 8, 1, false);
    });

    auto relu_5 = scratch.view(16384);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    auto conv6_6 = scratch.view(20480);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_3, conv6_weight, conv6_bias, window, 4, 8, 1, false);
    });

    auto relu_7 = scratch.view(24576);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(conv6_6[i], 0.f);
    });

    auto concat_8 = scratch.view(28672);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_8[i] = offset < 2048 ? relu_5[batch * 2048 + offset] : relu_7[batch * 2048 + offset - 2048];
    });

    auto pooled_9 = scratch.view(36864);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_9[i] = pool(i, concat_8, window, false);
    });

    auto conv10_10 = scratch.view(38912);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv10_10[i] = convolution(i, pooled_9, conv10_weight, conv10_bias, window, 16, 4, 1, false);
    });

    auto relu_11 = scratch.view(39424);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    auto conv12_12 = scratch.view(39936);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv12_12[i] = convolution(i, relu_11, conv12_weight, conv12_bias, window, 4, 8, 1, false);
    });

    auto relu_13 = scratch.view(40960);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_13[i] = fmaxf(conv12_12[i], 0.f);
    });

    auto conv14_14 = scratch.view(41984);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv14_14[i] = convolution(i, relu_11, conv14_weight, conv14_bias, window, 4, 8, 1, false);
    });

    auto relu_15 = scratch.view(43008);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    auto concat_16 = scratch.view(44032);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int batch = i / 1024, offset = i % 1024;
        concat_16[i] = offset < 512 ? relu_13[batch * 512 + offset] : relu_15[batch * 512 + offset - 512];
    });

    auto pooled_17 = scratch.view(46080);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_17[i] = pool(i, concat_16, window, true);
    });

    auto classifier_18 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_17[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_18[i] = sum;
    });
}
