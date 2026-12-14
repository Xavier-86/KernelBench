#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* conv2_weight = inputs[3].fp32();
    const auto* conv2_bias = inputs[4].fp32();
    const auto* conv5_weight = inputs[5].fp32();
    const auto* conv5_bias = inputs[6].fp32();
    const auto* conv9_weight = inputs[7].fp32();
    const auto* conv9_bias = inputs[8].fp32();
    const auto* conv11_weight = inputs[9].fp32();
    const auto* conv11_bias = inputs[10].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 52224 * sizeof(float), stream) != cudaSuccess) return;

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
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 1, false);
    });

    float* relu_3 = scratch + 12288;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    float* pooled_4 = scratch + 16384;
    parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_4[i] = pool(i, relu_3, window, false);
    });

    float* conv5_5 = scratch + 17408;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, pooled_4, conv5_weight, conv5_bias, window, 8, 16, 1, false);
    });

    float* relu_6 = scratch + 19456;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    float* upsampled_7 = scratch + 21504;
    parallel_for(8192, stream, [=] __device__ (int i) {
        upsampled_7[i] = relu_6[i / 256 * 64 + i / 32 % 8 * 8 + i % 16 / 2];
    });

    float* concat_8 = scratch + 29696;
    parallel_for(12288, stream, [=] __device__ (int i) {
        int batch = i / 6144, offset = i % 6144;
        concat_8[i] = offset < 2048 ? relu_3[batch * 2048 + offset] : upsampled_7[batch * 4096 + offset - 2048];
    });

    float* conv9_9 = scratch + 41984;
    parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, concat_8, conv9_weight, conv9_bias, window, 24, 8, 1, false);
    });

    float* relu_10 = scratch + 46080;
    parallel_for(4096, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    float* conv11_11 = scratch + 50176;
    parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 8, 4, 1, false);
    });

    float* probability_12 = output.fp32();
    parallel_for(2048, stream, [=] __device__ (int i) {
        probability_12[i] = exp(conv11_11[i] - reduce(conv11_11 + i - i / 256 % 4 * 256, 4, 256, Reduce::LogSumExp));
    });
    cudaFreeAsync(scratch, stream);
}
