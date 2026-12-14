#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv3_weight = inputs[3].fp32();
    const auto* conv3_bias = inputs[4].fp32();
    const auto* conv6_weight = inputs[5].fp32();
    const auto* conv6_bias = inputs[6].fp32();
    const auto* conv9_weight = inputs[7].fp32();
    const auto* conv9_bias = inputs[8].fp32();
    const auto* conv11_weight = inputs[9].fp32();
    const auto* conv11_bias = inputs[10].fp32();
    const auto* conv15_weight = inputs[11].fp32();
    const auto* conv15_bias = inputs[12].fp32();
    const auto* conv18_weight = inputs[13].fp32();
    const auto* conv18_bias = inputs[14].fp32();
    const auto* conv21_weight = inputs[15].fp32();
    const auto* conv21_bias = inputs[16].fp32();
    const auto* conv24_weight = inputs[17].fp32();
    const auto* conv24_bias = inputs[18].fp32();
    const auto* conv27_weight = inputs[19].fp32();
    const auto* conv27_bias = inputs[20].fp32();
    const auto* classifier_weight = inputs[21].fp32();
    const auto* classifier_bias = inputs[22].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 92216 * sizeof(float), stream) != cudaSuccess) return;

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

    float* relu_2 = scratch + 8192;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_2[i] = fmaxf(relu_1[i], 0.f);
    });

    float* conv3_3 = scratch + 12288;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv3_3[i] = convolution(i, relu_2, conv3_weight, conv3_bias, window, 8, 4, 1, false);
    });

    float* concat_4 = scratch + 14336;
    parallel_for(6144, stream, [=] __device__ (int i) {
        int batch = i / 3072, offset = i % 3072;
        concat_4[i] = offset < 2048 ? relu_1[batch * 2048 + offset] : conv3_3[batch * 1024 + offset - 2048];
    });

    float* relu_5 = scratch + 20480;
    parallel_for(6144, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(concat_4[i], 0.f);
    });

    float* conv6_6 = scratch + 26624;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 12, 4, 1, false);
    });

    float* concat_7 = scratch + 28672;
    parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_7[i] = offset < 3072 ? concat_4[batch * 3072 + offset] : conv6_6[batch * 1024 + offset - 3072];
    });

    float* relu_8 = scratch + 36864;
    parallel_for(8192, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(concat_7[i], 0.f);
    });

    float* conv9_9 = scratch + 45056;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 16, 4, 1, false);
    });

    float* concat_10 = scratch + 47104;
    parallel_for(10240, stream, [=] __device__ (int i) {
        int batch = i / 5120, offset = i % 5120;
        concat_10[i] = offset < 4096 ? concat_7[batch * 4096 + offset] : conv9_9[batch * 1024 + offset - 4096];
    });

    float* conv11_11 = scratch + 57344;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, concat_10, conv11_weight, conv11_bias, window, 20, 8, 1, false);
    });

    float* relu_12 = scratch + 61440;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    float* pooled_13 = scratch + 65536;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_13[i] = pool(i, relu_12, window, true);
    });

    float* relu_14 = scratch + 66560;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(pooled_13[i], 0.f);
    });

    float* conv15_15 = scratch + 67584;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv15_15[i] = convolution(i, relu_14, conv15_weight, conv15_bias, window, 8, 4, 1, false);
    });

    float* concat_16 = scratch + 68096;
    parallel_for(1536, stream, [=] __device__ (int i) {
        int batch = i / 768, offset = i % 768;
        concat_16[i] = offset < 512 ? pooled_13[batch * 512 + offset] : conv15_15[batch * 256 + offset - 512];
    });

    float* relu_17 = scratch + 69632;
    parallel_for(1536, stream, [=] __device__ (int i) {
        relu_17[i] = fmaxf(concat_16[i], 0.f);
    });

    float* conv18_18 = scratch + 71168;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv18_18[i] = convolution(i, relu_17, conv18_weight, conv18_bias, window, 12, 4, 1, false);
    });

    float* concat_19 = scratch + 71680;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int batch = i / 1024, offset = i % 1024;
        concat_19[i] = offset < 768 ? concat_16[batch * 768 + offset] : conv18_18[batch * 256 + offset - 768];
    });

    float* relu_20 = scratch + 73728;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_20[i] = fmaxf(concat_19[i], 0.f);
    });

    float* conv21_21 = scratch + 75776;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv21_21[i] = convolution(i, relu_20, conv21_weight, conv21_bias, window, 16, 4, 1, false);
    });

    float* concat_22 = scratch + 76288;
    parallel_for(2560, stream, [=] __device__ (int i) {
        int batch = i / 1280, offset = i % 1280;
        concat_22[i] = offset < 1024 ? concat_19[batch * 1024 + offset] : conv21_21[batch * 256 + offset - 1024];
    });

    float* relu_23 = scratch + 78848;
    parallel_for(2560, stream, [=] __device__ (int i) {
        relu_23[i] = fmaxf(concat_22[i], 0.f);
    });

    float* conv24_24 = scratch + 81408;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv24_24[i] = convolution(i, relu_23, conv24_weight, conv24_bias, window, 20, 4, 1, false);
    });

    float* concat_25 = scratch + 81920;
    parallel_for(3072, stream, [=] __device__ (int i) {
        int batch = i / 1536, offset = i % 1536;
        concat_25[i] = offset < 1280 ? concat_22[batch * 1280 + offset] : conv24_24[batch * 256 + offset - 1280];
    });

    float* relu_26 = scratch + 84992;
    parallel_for(3072, stream, [=] __device__ (int i) {
        relu_26[i] = fmaxf(concat_25[i], 0.f);
    });

    float* conv27_27 = scratch + 88064;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv27_27[i] = convolution(i, relu_26, conv27_weight, conv27_bias, window, 24, 4, 1, false);
    });

    float* concat_28 = scratch + 88576;
    parallel_for(3584, stream, [=] __device__ (int i) {
        int batch = i / 1792, offset = i % 1792;
        concat_28[i] = offset < 1536 ? concat_25[batch * 1536 + offset] : conv27_27[batch * 256 + offset - 1536];
    });

    float* pooled_29 = scratch + 92160;
    parallel_for(56, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_29[i] = pool(i, concat_28, window, true);
    });

    float* classifier_30 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 28; ++k)
            sum += pooled_29[row * 28 + k] * classifier_weight[col * 28 + k];
        classifier_30[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
