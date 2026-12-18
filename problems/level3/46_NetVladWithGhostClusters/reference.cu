#include "problem.cuh"

__device__ double reduce_logsumexp(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    double peak = x[best * stride];
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += exp(x[j * stride] - peak);
    return peak + log(sum);
}

__device__ double reduce_norm(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += double(x[j * stride]) * x[j * stride];
    return sqrt(sum);
}

__global__ void assignment_0_kernel(
    const float* descriptors,
    const float* assignment_weight,
    const float* assignment_bias,
    float* assignment_0) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 144) return;
    descriptors += instance * 192;
    assignment_weight += instance * 48;
    assignment_bias += instance * 6;
    assignment_0 += instance * 144;

    int row = i / 6, col = i % 6;
    float sum = assignment_bias[col];
    for (int k = 0; k < 8; ++k)
        sum += descriptors[row * 8 + k] * assignment_weight[col * 8 + k];
    assignment_0[i] = sum;
}

__global__ void residuals_1_kernel(
    const float* descriptors,
    const float* centers,
    const float* assignment_0,
    float* residuals_1) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    descriptors += instance * 192;
    centers += instance * 32;
    assignment_0 += instance * 144;
    residuals_1 += instance * 64;

    int batch = i / 32, cluster = i / 8 % 4, feature = i % 8;
    float sum = 0;
    for (int j = 0; j < 12; ++j) {
        int row = batch * 12 + j;
        float weight = assignment_0[row * 6 + cluster];
        sum += weight * (descriptors[row * 8 + feature] - centers[cluster * 8 + feature]);
    }
    residuals_1[i] = sum;
}

__global__ void intra_2_kernel(const float* residuals_1, float* intra_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    residuals_1 += instance * 64;
    intra_2 += instance * 64;

    intra_2[i] = residuals_1[i] / reduce_norm(residuals_1 + i / 8 * 8, 8, 1);
}

__global__ void descriptor_3_kernel(const float* intra_2, float* descriptor_3) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    intra_2 += instance * 64;
    descriptor_3 += instance * 64;

    descriptor_3[i] = intra_2[i] / reduce_norm(intra_2 + i / 32 * 32, 32, 1);
}

__global__ void channel_softmax(const float* x, float* y, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t start = i / 1 * 6 * 1 + i % 1;
    double log_sum = reduce_logsumexp(x + start, 6, 1);
    for (int c = 0; c < 6; ++c) {
        int64_t offset = start + c * 1;
        y[offset] = exp(x[offset] - log_sum);
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* descriptors = inputs[0].fp32();
    const float* centers = inputs[1].fp32();
    const float* assignment_weight = inputs[2].fp32();
    const float* assignment_bias = inputs[3].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 272 * instances, stream) != cudaSuccess)
        return;

    float* assignment_0 = scratch;
    assignment_0_kernel<<<instances, 256, 0, stream>>>(
        descriptors, assignment_weight, assignment_bias, assignment_0);

    int64_t vectors = 24LL * instances;
    channel_softmax<<<(vectors + 255) / 256, 256, 0, stream>>>(assignment_0, assignment_0, vectors);

    float* residuals_1 = scratch + 144LL * instances;
    residuals_1_kernel<<<instances, 128, 0, stream>>>(
        descriptors, centers, assignment_0, residuals_1);

    float* intra_2 = scratch + 208LL * instances;
    intra_2_kernel<<<instances, 128, 0, stream>>>(residuals_1, intra_2);

    float* descriptor_3 = output.fp32();
    descriptor_3_kernel<<<instances, 128, 0, stream>>>(intra_2, descriptor_3);
    cudaFreeAsync(scratch, stream);
}
