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

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 47104 * sizeof(float), stream) != cudaSuccess) return;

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

    float* concat_10 = output.fp32();
    parallel_for(10240, stream, [=] __device__ (int i) {
        int batch = i / 5120, offset = i % 5120;
        concat_10[i] = offset < 4096 ? concat_7[batch * 4096 + offset] : conv9_9[batch * 1024 + offset - 4096];
    });
    cudaFreeAsync(scratch, stream);
}
