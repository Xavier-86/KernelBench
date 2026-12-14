#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv3_weight = inputs[3].fp32();
    const auto* conv3_bias = inputs[4].fp32();
    const auto* conv6_weight = inputs[5].fp32();
    const auto* conv6_bias = inputs[6].fp32();
    const auto* conv8_weight = inputs[7].fp32();
    const auto* conv8_bias = inputs[8].fp32();
    const auto* conv10_weight = inputs[9].fp32();
    const auto* conv10_bias = inputs[10].fp32();
    const auto* hidden_weight = inputs[11].fp32();
    const auto* hidden_bias = inputs[12].fp32();
    const auto* classifier_weight = inputs[13].fp32();
    const auto* classifier_bias = inputs[14].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 13184 * sizeof(float), stream) != cudaSuccess) return;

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

    float* pooled_2 = scratch + 8192;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_2[i] = pool(i, relu_1, window, false);
    });

    float* conv3_3 = scratch + 9216;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv3_3[i] = convolution(i, pooled_2, conv3_weight, conv3_bias, window, 8, 8, 1, false);
    });

    float* relu_4 = scratch + 10240;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_4[i] = fmaxf(conv3_3[i], 0.f);
    });

    float* pooled_5 = scratch + 11264;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 4, 4}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_5[i] = pool(i, relu_4, window, false);
    });

    float* conv6_6 = scratch + 11520;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, pooled_5, conv6_weight, conv6_bias, window, 8, 8, 1, false);
    });

    float* relu_7 = scratch + 11776;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(conv6_6[i], 0.f);
    });

    float* conv8_8 = scratch + 12032;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv8_8[i] = convolution(i, relu_7, conv8_weight, conv8_bias, window, 8, 8, 1, false);
    });

    float* relu_9 = scratch + 12288;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(conv8_8[i], 0.f);
    });

    float* conv10_10 = scratch + 12544;
    parallel_for(256, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 4, 4}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv10_10[i] = convolution(i, relu_9, conv10_weight, conv10_bias, window, 8, 8, 1, false);
    });

    float* relu_11 = scratch + 12800;
    parallel_for(256, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(conv10_10[i], 0.f);
    });

    float* pooled_12 = scratch + 13056;
    parallel_for(64, stream, [=] __device__ (int i) {
        Window window{{1, 4, 4}, {1, 2, 2}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_12[i] = pool(i, relu_11, window, false);
    });

    float* hidden_13 = scratch + 13120;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = hidden_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += pooled_12[row * 32 + k] * hidden_weight[col * 32 + k];
        hidden_13[i] = sum;
    });

    float* relu_14 = scratch + 13152;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(hidden_13[i], 0.f);
    });

    float* classifier_15 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += relu_14[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_15[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
