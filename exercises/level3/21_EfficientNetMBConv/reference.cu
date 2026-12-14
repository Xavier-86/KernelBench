#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv4_weight = inputs[5].fp32();
    const auto* conv4_bias = inputs[6].fp32();
    const auto* shrink7_weight = inputs[7].fp32();
    const auto* shrink7_bias = inputs[8].fp32();
    const auto* expand9_weight = inputs[9].fp32();
    const auto* expand9_bias = inputs[10].fp32();
    const auto* conv11_weight = inputs[11].fp32();
    const auto* conv11_bias = inputs[12].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 53328 * sizeof(float), stream) != cudaSuccess) return;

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
    parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 16, 1, false);
    });

    float* silu_3 = scratch + 16384;
    parallel_for(8192, stream, [=] __device__ (int i) {
        silu_3[i] = conv2_2[i] * sigmoid(conv2_2[i]);
    });

    float* conv4_4 = scratch + 24576;
    parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, silu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
    });

    float* silu_5 = scratch + 32768;
    parallel_for(8192, stream, [=] __device__ (int i) {
        silu_5[i] = conv4_4[i] * sigmoid(conv4_4[i]);
    });

    float* pooled_6 = scratch + 40960;
    parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 1, 1}, {1, 16, 16},
                      {1, 16, 16}, {0, 0, 0}, {1, 1, 1}};
        pooled_6[i] = pool(i, silu_5, window, true);
    });

    float* shrink7_7 = scratch + 40992;
    parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink7_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_6[row * 16 + k] * shrink7_weight[col * 16 + k];
        shrink7_7[i] = sum;
    });

    float* silu_8 = scratch + 41000;
    parallel_for(8, stream, [=] __device__ (int i) {
        silu_8[i] = shrink7_7[i] * sigmoid(shrink7_7[i]);
    });

    float* expand9_9 = scratch + 41008;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand9_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_8[row * 4 + k] * expand9_weight[col * 4 + k];
        expand9_9[i] = sum;
    });

    float* gated_10 = scratch + 41040;
    parallel_for(8192, stream, [=] __device__ (int i) {
        gated_10[i] = silu_5[i] * sigmoid(expand9_9[i / 256]);
    });

    float* conv11_11 = scratch + 49232;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, gated_10, conv11_weight, conv11_bias, window, 16, 8, 1, false);
    });

    float* residual_12 = output.fp32();
    parallel_for(4096, stream, [=] __device__ (int i) {
        residual_12[i] = relu_1[i] + conv11_11[i];
    });
    cudaFreeAsync(scratch, stream);
}
