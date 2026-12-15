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
    auto conv19_weight = batch_view<const float>(inputs[15]);
    auto conv19_bias = batch_view<const float>(inputs[16]);
    auto conv21_weight = batch_view<const float>(inputs[17]);
    auto conv21_bias = batch_view<const float>(inputs[18]);
    auto conv23_weight = batch_view<const float>(inputs[19]);
    auto conv23_bias = batch_view<const float>(inputs[20]);
    auto conv25_weight = batch_view<const float>(inputs[21]);
    auto conv25_bias = batch_view<const float>(inputs[22]);
    auto conv27_weight = batch_view<const float>(inputs[23]);
    auto conv27_bias = batch_view<const float>(inputs[24]);
    auto conv31_weight = batch_view<const float>(inputs[25]);
    auto conv31_bias = batch_view<const float>(inputs[26]);
    auto classifier_weight = batch_view<const float>(inputs[27]);
    auto classifier_bias = batch_view<const float>(inputs[28]);

    BatchScratch scratch(67616, batch, stream);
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

    auto concat_17 = scratch.view(45056);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_17[i] = offset < 2048 ? concat_13[batch * 2048 + offset] : concat_16[batch * 2048 + offset - 2048];
    });

    auto pooled_18 = scratch.view(53248);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_18[i] = pool(i, concat_17, window, false);
    });

    auto conv19_19 = scratch.view(55296);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv19_19[i] = convolution(i, pooled_18, conv19_weight, conv19_bias, window, 16, 4, 1, false);
    });

    auto relu_20 = scratch.view(55808);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    auto conv21_21 = scratch.view(56320);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv21_21[i] = convolution(i, pooled_18, conv21_weight, conv21_bias, window, 16, 4, 1, false);
    });

    auto relu_22 = scratch.view(56832);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(conv21_21[i], 0.f);
    });

    auto conv23_23 = scratch.view(57344);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv23_23[i] = convolution(i, relu_22, conv23_weight, conv23_bias, window, 4, 4, 1, false);
    });

    auto relu_24 = scratch.view(57856);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_24[i] = fmaxf(conv23_23[i], 0.f);
    });

    auto conv25_25 = scratch.view(58368);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv25_25[i] = convolution(i, pooled_18, conv25_weight, conv25_bias, window, 16, 4, 1, false);
    });

    auto relu_26 = scratch.view(58880);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_26[i] = fmaxf(conv25_25[i], 0.f);
    });

    auto conv27_27 = scratch.view(59392);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 5, 5},
                      {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
        conv27_27[i] = convolution(i, relu_26, conv27_weight, conv27_bias, window, 4, 4, 1, false);
    });

    auto relu_28 = scratch.view(59904);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_28[i] = fmaxf(conv27_27[i], 0.f);
    });

    auto pool_branch_29 = scratch.view(60416);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        pool_branch_29[i] = pool(i, pooled_18, window, false);
    });

    auto concat_30 = scratch.view(62464);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int batch = i / 512, offset = i % 512;
        concat_30[i] = offset < 256 ? relu_20[batch * 256 + offset] : relu_24[batch * 256 + offset - 256];
    });

    auto conv31_31 = scratch.view(63488);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv31_31[i] = convolution(i, pool_branch_29, conv31_weight, conv31_bias, window, 16, 4, 1, false);
    });

    auto relu_32 = scratch.view(64000);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        relu_32[i] = fmaxf(conv31_31[i], 0.f);
    });

    auto concat_33 = scratch.view(64512);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int batch = i / 512, offset = i % 512;
        concat_33[i] = offset < 256 ? relu_28[batch * 256 + offset] : relu_32[batch * 256 + offset - 256];
    });

    auto concat_34 = scratch.view(65536);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int batch = i / 1024, offset = i % 1024;
        concat_34[i] = offset < 512 ? concat_30[batch * 512 + offset] : concat_33[batch * 512 + offset - 512];
    });

    auto pooled_35 = scratch.view(67584);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_35[i] = pool(i, concat_34, window, true);
    });

    auto classifier_36 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_35[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_36[i] = sum;
    });
}
