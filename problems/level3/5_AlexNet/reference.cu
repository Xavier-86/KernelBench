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
    auto conv8_weight = batch_view<const float>(inputs[7]);
    auto conv8_bias = batch_view<const float>(inputs[8]);
    auto conv10_weight = batch_view<const float>(inputs[9]);
    auto conv10_bias = batch_view<const float>(inputs[10]);
    auto hidden_weight = batch_view<const float>(inputs[11]);
    auto hidden_bias = batch_view<const float>(inputs[12]);
    auto classifier_weight = batch_view<const float>(inputs[13]);
    auto classifier_bias = batch_view<const float>(inputs[14]);

    BatchScratch scratch(13184, batch, stream);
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

    auto pooled_2 = scratch.view(8192);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_2[i] = pool(i, relu_1, window, false);
    });

    auto conv3_3 = scratch.view(9216);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv3_3[i] = convolution(i, pooled_2, conv3_weight, conv3_bias, window, 8, 8, 1, false);
    });

    auto relu_4 = scratch.view(10240);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        relu_4[i] = fmaxf(conv3_3[i], 0.f);
    });

    auto pooled_5 = scratch.view(11264);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_5[i] = pool(i, relu_4, window, false);
    });

    auto conv6_6 = scratch.view(11520);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, pooled_5, conv6_weight, conv6_bias, window, 8, 8, 1, false);
    });

    auto relu_7 = scratch.view(11776);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(conv6_6[i], 0.f);
    });

    auto conv8_8 = scratch.view(12032);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv8_8[i] = convolution(i, relu_7, conv8_weight, conv8_bias, window, 8, 8, 1, false);
    });

    auto relu_9 = scratch.view(12288);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(conv8_8[i], 0.f);
    });

    auto conv10_10 = scratch.view(12544);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv10_10[i] = convolution(i, relu_9, conv10_weight, conv10_bias, window, 8, 8, 1, false);
    });

    auto relu_11 = scratch.view(12800);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    auto pooled_12 = scratch.view(13056);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_12[i] = pool(i, relu_11, window, false);
    });

    auto hidden_13 = scratch.view(13120);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = hidden_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += pooled_12[row * 32 + k] * hidden_weight[col * 32 + k];
        hidden_13[i] = sum;
    });

    auto relu_14 = scratch.view(13152);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(hidden_13[i], 0.f);
    });

    auto classifier_15 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += relu_14[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_15[i] = sum;
    });
}
