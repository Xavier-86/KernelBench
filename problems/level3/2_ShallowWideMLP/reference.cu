#include "problem.cuh"

__global__ void layer0_0_kernel(
    const float* features,
    const float* layer0_weight,
    const float* layer0_bias,
    float* layer0_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    features += instance * 128;
    layer0_weight += instance * 2048;
    layer0_bias += instance * 64;
    layer0_0 += instance * 256;

    int row = i / 64, col = i % 64;
    float sum = layer0_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += features[row * 32 + k] * layer0_weight[col * 32 + k];
    layer0_0[i] = sum;
}

__global__ void relu_1_kernel(const float* layer0_0, float* relu_1) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer0_0 += instance * 256;
    relu_1 += instance * 256;

    relu_1[i] = fmaxf(layer0_0[i], 0.f);
}

__global__ void layer1_2_kernel(
    const float* layer1_weight,
    const float* layer1_bias,
    const float* relu_1,
    float* layer1_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer1_weight += instance * 4096;
    layer1_bias += instance * 64;
    relu_1 += instance * 256;
    layer1_2 += instance * 256;

    int row = i / 64, col = i % 64;
    float sum = layer1_bias[col];
    for (int k = 0; k < 64; ++k)
        sum += relu_1[row * 64 + k] * layer1_weight[col * 64 + k];
    layer1_2[i] = sum;
}

__global__ void relu_3_kernel(const float* layer1_2, float* relu_3) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    layer1_2 += instance * 256;
    relu_3 += instance * 256;

    relu_3[i] = fmaxf(layer1_2[i], 0.f);
}

__global__ void classifier_4_kernel(
    const float* classifier_weight,
    const float* classifier_bias,
    const float* relu_3,
    float* classifier_4) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    classifier_weight += instance * 512;
    classifier_bias += instance * 8;
    relu_3 += instance * 256;
    classifier_4 += instance * 32;

    int row = i / 8, col = i % 8;
    float sum = classifier_bias[col];
    for (int k = 0; k < 64; ++k)
        sum += relu_3[row * 64 + k] * classifier_weight[col * 64 + k];
    classifier_4[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* features = inputs[0].fp32();
    const float* layer0_weight = inputs[1].fp32();
    const float* layer0_bias = inputs[2].fp32();
    const float* layer1_weight = inputs[3].fp32();
    const float* layer1_bias = inputs[4].fp32();
    const float* classifier_weight = inputs[5].fp32();
    const float* classifier_bias = inputs[6].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 1024 * instances, stream) != cudaSuccess)
        return;

    float* layer0_0 = scratch;
    layer0_0_kernel<<<instances, 256, 0, stream>>>(
        features, layer0_weight, layer0_bias, layer0_0);

    float* relu_1 = scratch + 256LL * instances;
    relu_1_kernel<<<instances, 256, 0, stream>>>(layer0_0, relu_1);

    float* layer1_2 = scratch + 512LL * instances;
    layer1_2_kernel<<<instances, 256, 0, stream>>>(layer1_weight, layer1_bias, relu_1, layer1_2);

    float* relu_3 = scratch + 768LL * instances;
    relu_3_kernel<<<instances, 256, 0, stream>>>(layer1_2, relu_3);

    float* classifier_4 = output.fp32();
    classifier_4_kernel<<<instances, 32, 0, stream>>>(
        classifier_weight, classifier_bias, relu_3, classifier_4);
    cudaFreeAsync(scratch, stream);
}
