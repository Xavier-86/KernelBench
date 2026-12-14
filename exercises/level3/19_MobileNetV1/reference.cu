#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv4_weight = inputs[5].fp32();
    const auto* conv4_bias = inputs[6].fp32();
    const auto* conv7_weight = inputs[7].fp32();
    const auto* conv7_bias = inputs[8].fp32();
    const auto* conv9_weight = inputs[9].fp32();
    const auto* conv9_bias = inputs[10].fp32();
    const auto* conv11_weight = inputs[11].fp32();
    const auto* conv11_bias = inputs[12].fp32();
    const auto* conv13_weight = inputs[13].fp32();
    const auto* conv13_bias = inputs[14].fp32();
    const auto* classifier_weight = inputs[15].fp32();
    const auto* classifier_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 33808 * sizeof(float), stream) != cudaSuccess) return;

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
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 8, false);
    });

    float* relu_3 = scratch + 12288;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    float* conv4_4 = scratch + 16384;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv4_4[i] = convolution(i, relu_3, conv4_weight, conv4_bias, window, 8, 8, 1, false);
    });

    float* relu_5 = scratch + 20480;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(conv4_4[i], 0.f);
    });

    float* pooled_6 = scratch + 24576;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_6[i] = pool(i, relu_5, window, false);
    });

    float* conv7_7 = scratch + 25600;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv7_7[i] = convolution(i, pooled_6, conv7_weight, conv7_bias, window, 8, 8, 8, false);
    });

    float* relu_8 = scratch + 26624;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(conv7_7[i], 0.f);
    });

    float* conv9_9 = scratch + 27648;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 8, 8, 1, false);
    });

    float* relu_10 = scratch + 28672;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    float* conv11_11 = scratch + 29696;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 8, 8, 8, false);
    });

    float* relu_12 = scratch + 30720;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_12[i] = fmaxf(conv11_11[i], 0.f);
    });

    float* conv13_13 = scratch + 31744;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv13_13[i] = convolution(i, relu_12, conv13_weight, conv13_bias, window, 8, 8, 1, false);
    });

    float* relu_14 = scratch + 32768;
    parallel_for(1024, stream, [=] __device__ (int i) {
        relu_14[i] = fmaxf(conv13_13[i], 0.f);
    });

    float* pooled_15 = scratch + 33792;
    parallel_for(16, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 1, 1}, {1, 8, 8},
                      {1, 8, 8}, {0, 0, 0}, {1, 1, 1}};
        pooled_15[i] = pool(i, relu_14, window, true);
    });

    float* classifier_16 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += pooled_15[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_16[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
