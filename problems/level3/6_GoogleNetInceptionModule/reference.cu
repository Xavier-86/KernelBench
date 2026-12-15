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
    auto conv8_weight = batch_view<const float>(inputs[9]);
    auto conv8_bias = batch_view<const float>(inputs[10]);
    auto conv10_weight = batch_view<const float>(inputs[11]);
    auto conv10_bias = batch_view<const float>(inputs[12]);
    auto conv14_weight = batch_view<const float>(inputs[13]);
    auto conv14_bias = batch_view<const float>(inputs[14]);

    BatchScratch scratch(45056, batch, stream);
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
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_1, conv4_weight, conv4_bias, window, 8, 4, 1, false);
    });

    auto relu_5 = scratch.view(14336);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    auto conv6_6 = scratch.view(16384);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 4, 4, 1, false);
    });

    auto relu_7 = scratch.view(18432);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(conv6_6[i], 0.f);
    });

    auto conv8_8 = scratch.view(20480);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv8_8[i] = convolution(i, relu_1, conv8_weight, conv8_bias, window, 8, 4, 1, false);
    });

    auto relu_9 = scratch.view(22528);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(conv8_8[i], 0.f);
    });

    auto conv10_10 = scratch.view(24576);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 5, 5},
                      {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
        conv10_10[i] = convolution(i, relu_9, conv10_weight, conv10_bias, window, 4, 4, 1, false);
    });

    auto relu_11 = scratch.view(26624);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    auto pool_branch_12 = scratch.view(28672);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        pool_branch_12[i] = pool(i, relu_1, window, false);
    });

    auto concat_13 = scratch.view(32768);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int batch = i / 2048, offset = i % 2048;
        concat_13[i] = offset < 1024 ? relu_3[batch * 1024 + offset] : relu_7[batch * 1024 + offset - 1024];
    });

    auto conv14_14 = scratch.view(36864);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv14_14[i] = convolution(i, pool_branch_12, conv14_weight, conv14_bias, window, 8, 4, 1, false);
    });

    auto relu_15 = scratch.view(38912);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    auto concat_16 = scratch.view(40960);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int batch = i / 2048, offset = i % 2048;
        concat_16[i] = offset < 1024 ? relu_11[batch * 1024 + offset] : relu_15[batch * 1024 + offset - 1024];
    });

    auto concat_17 = batch_view<float>(output);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_17[i] = offset < 2048 ? concat_13[batch * 2048 + offset] : concat_16[batch * 2048 + offset - 2048];
    });
}
