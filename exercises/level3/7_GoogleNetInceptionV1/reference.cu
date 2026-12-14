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
    const auto* conv8_weight = inputs[9].fp32();
    const auto* conv8_bias = inputs[10].fp32();
    const auto* conv10_weight = inputs[11].fp32();
    const auto* conv10_bias = inputs[12].fp32();
    const auto* conv14_weight = inputs[13].fp32();
    const auto* conv14_bias = inputs[14].fp32();
    const auto* conv19_weight = inputs[15].fp32();
    const auto* conv19_bias = inputs[16].fp32();
    const auto* conv21_weight = inputs[17].fp32();
    const auto* conv21_bias = inputs[18].fp32();
    const auto* conv23_weight = inputs[19].fp32();
    const auto* conv23_bias = inputs[20].fp32();
    const auto* conv25_weight = inputs[21].fp32();
    const auto* conv25_bias = inputs[22].fp32();
    const auto* conv27_weight = inputs[23].fp32();
    const auto* conv27_bias = inputs[24].fp32();
    const auto* conv31_weight = inputs[25].fp32();
    const auto* conv31_bias = inputs[26].fp32();
    const auto* classifier_weight = inputs[27].fp32();
    const auto* classifier_bias = inputs[28].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 67616 * sizeof(float), stream) != cudaSuccess) return;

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
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_1, conv4_weight, conv4_bias, window, 8, 4, 1, false);
    });

    float* relu_5 = scratch + 14336;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    float* conv6_6 = scratch + 16384;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 4, 4, 1, false);
    });

    float* relu_7 = scratch + 18432;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(conv6_6[i], 0.f);
    });

    float* conv8_8 = scratch + 20480;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv8_8[i] = convolution(i, relu_1, conv8_weight, conv8_bias, window, 8, 4, 1, false);
    });

    float* relu_9 = scratch + 22528;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(conv8_8[i], 0.f);
    });

    float* conv10_10 = scratch + 24576;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 5, 5},
                      {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
        conv10_10[i] = convolution(i, relu_9, conv10_weight, conv10_bias, window, 4, 4, 1, false);
    });

    float* relu_11 = scratch + 26624;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    float* pool_branch_12 = scratch + 28672;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        pool_branch_12[i] = pool(i, relu_1, window, false);
    });

    float* concat_13 = scratch + 32768;
    parallel_for(4096, stream, [=] __device__ (int i) {
        int batch = i / 2048, offset = i % 2048;
        concat_13[i] = offset < 1024 ? relu_3[batch * 1024 + offset] : relu_7[batch * 1024 + offset - 1024];
    });

    float* conv14_14 = scratch + 36864;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv14_14[i] = convolution(i, pool_branch_12, conv14_weight, conv14_bias, window, 8, 4, 1, false);
    });

    float* relu_15 = scratch + 38912;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    float* concat_16 = scratch + 40960;
    parallel_for(4096, stream, [=] __device__ (int i) {
        int batch = i / 2048, offset = i % 2048;
        concat_16[i] = offset < 1024 ? relu_11[batch * 1024 + offset] : relu_15[batch * 1024 + offset - 1024];
    });

    float* concat_17 = scratch + 45056;
    parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_17[i] = offset < 2048 ? concat_13[batch * 2048 + offset] : concat_16[batch * 2048 + offset - 2048];
    });

    float* pooled_18 = scratch + 53248;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_18[i] = pool(i, concat_17, window, false);
    });

    float* conv19_19 = scratch + 55296;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv19_19[i] = convolution(i, pooled_18, conv19_weight, conv19_bias, window, 16, 4, 1, false);
    });

    float* relu_20 = scratch + 55808;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(conv19_19[i], 0.f);
    });

    float* conv21_21 = scratch + 56320;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv21_21[i] = convolution(i, pooled_18, conv21_weight, conv21_bias, window, 16, 4, 1, false);
    });

    float* relu_22 = scratch + 56832;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_22[i] = fmaxf(conv21_21[i], 0.f);
    });

    float* conv23_23 = scratch + 57344;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv23_23[i] = convolution(i, relu_22, conv23_weight, conv23_bias, window, 4, 4, 1, false);
    });

    float* relu_24 = scratch + 57856;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_24[i] = fmaxf(conv23_23[i], 0.f);
    });

    float* conv25_25 = scratch + 58368;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv25_25[i] = convolution(i, pooled_18, conv25_weight, conv25_bias, window, 16, 4, 1, false);
    });

    float* relu_26 = scratch + 58880;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_26[i] = fmaxf(conv25_25[i], 0.f);
    });

    float* conv27_27 = scratch + 59392;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 5, 5},
                      {1, 1, 1}, {0, 2, 2}, {1, 1, 1}};
        conv27_27[i] = convolution(i, relu_26, conv27_weight, conv27_bias, window, 4, 4, 1, false);
    });

    float* relu_28 = scratch + 59904;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_28[i] = fmaxf(conv27_27[i], 0.f);
    });

    float* pool_branch_29 = scratch + 60416;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        pool_branch_29[i] = pool(i, pooled_18, window, false);
    });

    float* concat_30 = scratch + 62464;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int batch = i / 512, offset = i % 512;
        concat_30[i] = offset < 256 ? relu_20[batch * 256 + offset] : relu_24[batch * 256 + offset - 256];
    });

    float* conv31_31 = scratch + 63488;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv31_31[i] = convolution(i, pool_branch_29, conv31_weight, conv31_bias, window, 16, 4, 1, false);
    });

    float* relu_32 = scratch + 64000;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_32[i] = fmaxf(conv31_31[i], 0.f);
    });

    float* concat_33 = scratch + 64512;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int batch = i / 512, offset = i % 512;
        concat_33[i] = offset < 256 ? relu_28[batch * 256 + offset] : relu_32[batch * 256 + offset - 256];
    });

    float* concat_34 = scratch + 65536;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int batch = i / 1024, offset = i % 1024;
        concat_34[i] = offset < 512 ? concat_30[batch * 512 + offset] : concat_33[batch * 512 + offset - 512];
    });

    float* pooled_35 = scratch + 67584;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_35[i] = pool(i, concat_34, window, true);
    });

    float* classifier_36 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_35[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_36[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
