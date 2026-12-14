#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* features = inputs[0].fp32();
    const auto* layer0_weight = inputs[1].fp32();
    const auto* layer0_bias = inputs[2].fp32();
    const auto* layer1_weight = inputs[3].fp32();
    const auto* layer1_bias = inputs[4].fp32();
    const auto* layer2_weight = inputs[5].fp32();
    const auto* layer2_bias = inputs[6].fp32();
    const auto* layer3_weight = inputs[7].fp32();
    const auto* layer3_bias = inputs[8].fp32();
    const auto* layer4_weight = inputs[9].fp32();
    const auto* layer4_bias = inputs[10].fp32();
    const auto* layer5_weight = inputs[11].fp32();
    const auto* layer5_bias = inputs[12].fp32();
    const auto* classifier_weight = inputs[13].fp32();
    const auto* classifier_bias = inputs[14].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 384 * sizeof(float), stream) != cudaSuccess) return;

    float* layer0_0 = scratch + 0;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer0_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += features[row * 32 + k] * layer0_weight[col * 32 + k];
        layer0_0[i] = sum;
    });

    float* relu_1 = scratch + 32;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(layer0_0[i], 0.f);
    });

    float* layer1_2 = scratch + 64;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer1_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_1[row * 8 + k] * layer1_weight[col * 8 + k];
        layer1_2[i] = sum;
    });

    float* relu_3 = scratch + 96;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(layer1_2[i], 0.f);
    });

    float* layer2_4 = scratch + 128;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer2_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_3[row * 8 + k] * layer2_weight[col * 8 + k];
        layer2_4[i] = sum;
    });

    float* relu_5 = scratch + 160;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(layer2_4[i], 0.f);
    });

    float* layer3_6 = scratch + 192;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer3_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_5[row * 8 + k] * layer3_weight[col * 8 + k];
        layer3_6[i] = sum;
    });

    float* relu_7 = scratch + 224;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(layer3_6[i], 0.f);
    });

    float* layer4_8 = scratch + 256;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer4_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_7[row * 8 + k] * layer4_weight[col * 8 + k];
        layer4_8[i] = sum;
    });

    float* relu_9 = scratch + 288;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(layer4_8[i], 0.f);
    });

    float* layer5_10 = scratch + 320;
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer5_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_9[row * 8 + k] * layer5_weight[col * 8 + k];
        layer5_10[i] = sum;
    });

    float* relu_11 = scratch + 352;
    parallel_for(32, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(layer5_10[i], 0.f);
    });

    float* classifier_12 = output.fp32();
    parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_11[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_12[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
