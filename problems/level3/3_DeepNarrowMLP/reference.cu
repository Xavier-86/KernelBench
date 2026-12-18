#include "problem.cuh"

__global__ void layer0_0_kernel(
    const float* features,
    const float* layer0_weight,
    const float* layer0_bias,
    float* layer0_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    features += instance * 128;
    layer0_weight += instance * 256;
    layer0_bias += instance * 8;
    layer0_0 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = layer0_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += features[row * 32 + k] * layer0_weight[col * 32 + k];
    layer0_0[i] = sum;
}

__global__ void relu_1_kernel(const float* layer0_0, float* relu_1) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer0_0 += instance * 32;
    relu_1 += instance * 32;

    relu_1[i] = fmaxf(layer0_0[i], 0.f);
}

__global__ void layer1_2_kernel(
    const float* layer1_weight,
    const float* layer1_bias,
    const float* relu_1,
    float* layer1_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer1_weight += instance * 64;
    layer1_bias += instance * 8;
    relu_1 += instance * 32;
    layer1_2 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = layer1_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_1[row * 8 + k] * layer1_weight[col * 8 + k];
    layer1_2[i] = sum;
}

__global__ void relu_3_kernel(const float* layer1_2, float* relu_3) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer1_2 += instance * 32;
    relu_3 += instance * 32;

    relu_3[i] = fmaxf(layer1_2[i], 0.f);
}

__global__ void layer2_4_kernel(
    const float* layer2_weight,
    const float* layer2_bias,
    const float* relu_3,
    float* layer2_4) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer2_weight += instance * 64;
    layer2_bias += instance * 8;
    relu_3 += instance * 32;
    layer2_4 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = layer2_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_3[row * 8 + k] * layer2_weight[col * 8 + k];
    layer2_4[i] = sum;
}

__global__ void relu_5_kernel(const float* layer2_4, float* relu_5) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer2_4 += instance * 32;
    relu_5 += instance * 32;

    relu_5[i] = fmaxf(layer2_4[i], 0.f);
}

__global__ void layer3_6_kernel(
    const float* layer3_weight,
    const float* layer3_bias,
    const float* relu_5,
    float* layer3_6) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer3_weight += instance * 64;
    layer3_bias += instance * 8;
    relu_5 += instance * 32;
    layer3_6 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = layer3_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_5[row * 8 + k] * layer3_weight[col * 8 + k];
    layer3_6[i] = sum;
}

__global__ void relu_7_kernel(const float* layer3_6, float* relu_7) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer3_6 += instance * 32;
    relu_7 += instance * 32;

    relu_7[i] = fmaxf(layer3_6[i], 0.f);
}

__global__ void layer4_8_kernel(
    const float* layer4_weight,
    const float* layer4_bias,
    const float* relu_7,
    float* layer4_8) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer4_weight += instance * 64;
    layer4_bias += instance * 8;
    relu_7 += instance * 32;
    layer4_8 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = layer4_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_7[row * 8 + k] * layer4_weight[col * 8 + k];
    layer4_8[i] = sum;
}

__global__ void relu_9_kernel(const float* layer4_8, float* relu_9) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer4_8 += instance * 32;
    relu_9 += instance * 32;

    relu_9[i] = fmaxf(layer4_8[i], 0.f);
}

__global__ void layer5_10_kernel(
    const float* layer5_weight,
    const float* layer5_bias,
    const float* relu_9,
    float* layer5_10) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer5_weight += instance * 64;
    layer5_bias += instance * 8;
    relu_9 += instance * 32;
    layer5_10 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = layer5_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_9[row * 8 + k] * layer5_weight[col * 8 + k];
    layer5_10[i] = sum;
}

__global__ void relu_11_kernel(const float* layer5_10, float* relu_11) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer5_10 += instance * 32;
    relu_11 += instance * 32;

    relu_11[i] = fmaxf(layer5_10[i], 0.f);
}

__global__ void classifier_12_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* relu_11,
    float* classifier_12) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    classifier_weight += instance * 64;
    classifier_bias += instance * 8;
    relu_11 += instance * 32;
    classifier_12 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = classifier_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += relu_11[row * 8 + k] * classifier_weight[col * 8 + k];
    classifier_12[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* features = inputs[0].fp32();
    const float* layer0_weight = inputs[1].fp32();
    const float* layer0_bias = inputs[2].fp32();
    const float* layer1_weight = inputs[3].fp32();
    const float* layer1_bias = inputs[4].fp32();
    const float* layer2_weight = inputs[5].fp32();
    const float* layer2_bias = inputs[6].fp32();
    const float* layer3_weight = inputs[7].fp32();
    const float* layer3_bias = inputs[8].fp32();
    const float* layer4_weight = inputs[9].fp32();
    const float* layer4_bias = inputs[10].fp32();
    const float* layer5_weight = inputs[11].fp32();
    const float* layer5_bias = inputs[12].fp32();
    const float* classifier_weight = inputs[13].fp32();
    const float* classifier_bias = inputs[14].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 384 * instances, stream) != cudaSuccess)
        return;

    float* layer0_0 = scratch;
    layer0_0_kernel<<<instances, 32, 0, stream>>>(features, layer0_weight, layer0_bias, layer0_0);

    float* relu_1 = scratch + 32LL * instances;
    relu_1_kernel<<<instances, 32, 0, stream>>>(layer0_0, relu_1);

    float* layer1_2 = scratch + 64LL * instances;
    layer1_2_kernel<<<instances, 32, 0, stream>>>(layer1_weight, layer1_bias, relu_1, layer1_2);

    float* relu_3 = scratch + 96LL * instances;
    relu_3_kernel<<<instances, 32, 0, stream>>>(layer1_2, relu_3);

    float* layer2_4 = scratch + 128LL * instances;
    layer2_4_kernel<<<instances, 32, 0, stream>>>(layer2_weight, layer2_bias, relu_3, layer2_4);

    float* relu_5 = scratch + 160LL * instances;
    relu_5_kernel<<<instances, 32, 0, stream>>>(layer2_4, relu_5);

    float* layer3_6 = scratch + 192LL * instances;
    layer3_6_kernel<<<instances, 32, 0, stream>>>(layer3_weight, layer3_bias, relu_5, layer3_6);

    float* relu_7 = scratch + 224LL * instances;
    relu_7_kernel<<<instances, 32, 0, stream>>>(layer3_6, relu_7);

    float* layer4_8 = scratch + 256LL * instances;
    layer4_8_kernel<<<instances, 32, 0, stream>>>(layer4_weight, layer4_bias, relu_7, layer4_8);

    float* relu_9 = scratch + 288LL * instances;
    relu_9_kernel<<<instances, 32, 0, stream>>>(layer4_8, relu_9);

    float* layer5_10 = scratch + 320LL * instances;
    layer5_10_kernel<<<instances, 32, 0, stream>>>(layer5_weight, layer5_bias, relu_9, layer5_10);

    float* relu_11 = scratch + 352LL * instances;
    relu_11_kernel<<<instances, 32, 0, stream>>>(layer5_10, relu_11);

    float* classifier_12 = output.fp32();
    classifier_12_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, relu_11, classifier_12);
    cudaFreeAsync(scratch, stream);
}
