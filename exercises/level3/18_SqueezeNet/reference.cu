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
    const auto* conv10_weight = inputs[9].fp32();
    const auto* conv10_bias = inputs[10].fp32();
    const auto* conv12_weight = inputs[11].fp32();
    const auto* conv12_bias = inputs[12].fp32();
    const auto* conv14_weight = inputs[13].fp32();
    const auto* conv14_bias = inputs[14].fp32();
    const auto* classifier_weight = inputs[15].fp32();
    const auto* classifier_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 46112 * sizeof(float), stream) != cudaSuccess) return;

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
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 4, 8, 1, false);
    });

    float* relu_5 = scratch + 16384;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    float* conv6_6 = scratch + 20480;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_3, conv6_weight, conv6_bias, window, 4, 8, 1, false);
    });

    float* relu_7 = scratch + 24576;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(conv6_6[i], 0.f);
    });

    float* concat_8 = scratch + 28672;
    parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_8[i] = offset < 2048 ? relu_5[batch * 2048 + offset] : relu_7[batch * 2048 + offset - 2048];
    });

    float* pooled_9 = scratch + 36864;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_9[i] = pool(i, concat_8, window, false);
    });

    float* conv10_10 = scratch + 38912;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv10_10[i] = convolution(i, pooled_9, conv10_weight, conv10_bias, window, 16, 4, 1, false);
    });

    float* relu_11 = scratch + 39424;
    parallel_for(512, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    float* conv12_12 = scratch + 39936;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv12_12[i] = convolution(i, relu_11, conv12_weight, conv12_bias, window, 4, 8, 1, false);
    });

    float* relu_13 = scratch + 40960;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_13[i] = fmaxf(conv12_12[i], 0.f);
    });

    float* conv14_14 = scratch + 41984;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv14_14[i] = convolution(i, relu_11, conv14_weight, conv14_bias, window, 4, 8, 1, false);
    });

    float* relu_15 = scratch + 43008;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_15[i] = fmaxf(conv14_14[i], 0.f);
    });

    float* concat_16 = scratch + 44032;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int batch = i / 1024, offset = i % 1024;
        concat_16[i] = offset < 512 ? relu_13[batch * 512 + offset] : relu_15[batch * 512 + offset - 512];
    });

    float* pooled_17 = scratch + 46080;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_17[i] = pool(i, concat_16, window, true);
    });

    float* classifier_18 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_17[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_18[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
