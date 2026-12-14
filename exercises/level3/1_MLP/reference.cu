#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* features = inputs[0].fp32();
    const auto* layer0_weight = inputs[1].fp32();
    const auto* layer0_bias = inputs[2].fp32();
    const auto* layer1_weight = inputs[3].fp32();
    const auto* layer1_bias = inputs[4].fp32();
    const auto* classifier_weight = inputs[5].fp32();
    const auto* classifier_bias = inputs[6].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 512 * sizeof(float), stream) != cudaSuccess) return;

    float* layer0_0 = scratch + 0;
    parallel_for(128, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = layer0_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += features[row * 32 + k] * layer0_weight[col * 32 + k];
        layer0_0[i] = sum;
    });

    float* relu_1 = scratch + 128;
    parallel_for(128, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(layer0_0[i], 0.f);
    });

    float* layer1_2 = scratch + 256;
    parallel_for(128, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = layer1_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += relu_1[row * 32 + k] * layer1_weight[col * 32 + k];
        layer1_2[i] = sum;
    });

    float* relu_3 = scratch + 384;
    parallel_for(128, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(layer1_2[i], 0.f);
    });

    float* classifier_4 = output.fp32();
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = classifier_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += relu_3[row * 32 + k] * classifier_weight[col * 32 + k];
        classifier_4[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
