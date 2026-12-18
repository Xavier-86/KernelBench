#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__device__ float normalize(const float* x, int count, int position, float eps) {
    double mean = reduce_mean(x, count, 1);
    double variance = 0;
    for (int j = 0; j < count; ++j) {
        double diff = x[j] - mean;
        variance += diff * diff;
    }
    return (x[position] - mean) / sqrt(variance / count + eps);
}

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void normalized_0_kernel(const float* tokens, float* normalized_0) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens += instance * 512;
    normalized_0 += instance * 512;

    normalized_0[i] = normalize(tokens + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void gpt_query_1_kernel(
    const float* gpt_query_weight,
    const float* gpt_query_bias,
    const float* normalized_0,
    float* gpt_query_1) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    gpt_query_weight += instance * 256;
    gpt_query_bias += instance * 16;
    normalized_0 += instance * 512;
    gpt_query_1 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = gpt_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_0[row * 16 + k] * gpt_query_weight[col * 16 + k];
    gpt_query_1[i] = sum;
}

__global__ void gpt_key_2_kernel(
    const float* gpt_key_weight,
    const float* gpt_key_bias,
    const float* normalized_0,
    float* gpt_key_2) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    gpt_key_weight += instance * 256;
    gpt_key_bias += instance * 16;
    normalized_0 += instance * 512;
    gpt_key_2 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = gpt_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_0[row * 16 + k] * gpt_key_weight[col * 16 + k];
    gpt_key_2[i] = sum;
}

__global__ void gpt_value_3_kernel(
    const float* gpt_value_weight,
    const float* gpt_value_bias,
    const float* normalized_0,
    float* gpt_value_3) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    gpt_value_weight += instance * 256;
    gpt_value_bias += instance * 16;
    normalized_0 += instance * 512;
    gpt_value_3 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = gpt_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_0[row * 16 + k] * gpt_value_weight[col * 16 + k];
    gpt_value_3[i] = sum;
}

__global__ void causal_attention_4_kernel(
    const float* gpt_query_1,
    const float* gpt_key_2,
    const float* gpt_value_3,
    float* causal_attention_4) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    gpt_query_1 += instance * 512;
    gpt_key_2 += instance * 512;
    gpt_value_3 += instance * 512;
    causal_attention_4 += instance * 512;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 16;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 16; ++j) {
        int key = query + (j - position) * 16;
        if (!(j <= position)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += gpt_query_1[query + k] * gpt_key_2[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * gpt_value_3[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    causal_attention_4[i] = sum / total;
}

__global__ void gpt_projection_5_kernel(
    const float* gpt_projection_weight,
    const float* gpt_projection_bias,
    const float* causal_attention_4,
    float* gpt_projection_5) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    gpt_projection_weight += instance * 256;
    gpt_projection_bias += instance * 16;
    causal_attention_4 += instance * 512;
    gpt_projection_5 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = gpt_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += causal_attention_4[row * 16 + k] * gpt_projection_weight[col * 16 + k];
    gpt_projection_5[i] = sum;
}

__global__ void residual_6_kernel(
    const float* tokens,
    const float* gpt_projection_5,
    float* residual_6) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens += instance * 512;
    gpt_projection_5 += instance * 512;
    residual_6 += instance * 512;

    residual_6[i] = tokens[i] + gpt_projection_5[i];
}

__global__ void normalized_7_kernel(const float* residual_6, float* normalized_7) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    residual_6 += instance * 512;
    normalized_7 += instance * 512;

    normalized_7[i] = normalize(residual_6 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void gpt_up_8_kernel(
    const float* gpt_up_weight,
    const float* gpt_up_bias,
    const float* normalized_7,
    float* gpt_up_8) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    gpt_up_weight += instance * 512;
    gpt_up_bias += instance * 32;
    normalized_7 += instance * 512;
    gpt_up_8 += instance * 1024;

    int row = i / 32, col = i % 32;
    float sum = gpt_up_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_7[row * 16 + k] * gpt_up_weight[col * 16 + k];
    gpt_up_8[i] = sum;
}

__global__ void gelu_9_kernel(const float* gpt_up_8, float* gelu_9) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    gpt_up_8 += instance * 1024;
    gelu_9 += instance * 1024;

    gelu_9[i] = gelu(gpt_up_8[i]);
}

__global__ void gpt_down_10_kernel(
    const float* gpt_down_weight,
    const float* gpt_down_bias,
    const float* gelu_9,
    float* gpt_down_10) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    gpt_down_weight += instance * 512;
    gpt_down_bias += instance * 16;
    gelu_9 += instance * 1024;
    gpt_down_10 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = gpt_down_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += gelu_9[row * 32 + k] * gpt_down_weight[col * 32 + k];
    gpt_down_10[i] = sum;
}

__global__ void residual_11_kernel(
    const float* residual_6,
    const float* gpt_down_10,
    float* residual_11) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    residual_6 += instance * 512;
    gpt_down_10 += instance * 512;
    residual_11 += instance * 512;

    residual_11[i] = residual_6[i] + gpt_down_10[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* tokens = inputs[0].fp32();
    const float* gpt_query_weight = inputs[1].fp32();
    const float* gpt_query_bias = inputs[2].fp32();
    const float* gpt_key_weight = inputs[3].fp32();
    const float* gpt_key_bias = inputs[4].fp32();
    const float* gpt_value_weight = inputs[5].fp32();
    const float* gpt_value_bias = inputs[6].fp32();
    const float* gpt_projection_weight = inputs[7].fp32();
    const float* gpt_projection_bias = inputs[8].fp32();
    const float* gpt_up_weight = inputs[9].fp32();
    const float* gpt_up_bias = inputs[10].fp32();
    const float* gpt_down_weight = inputs[11].fp32();
    const float* gpt_down_bias = inputs[12].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6656 * instances, stream) != cudaSuccess)
        return;

    float* normalized_0 = scratch;
    normalized_0_kernel<<<2 * instances, 256, 0, stream>>>(tokens, normalized_0);

    float* gpt_query_1 = scratch + 512LL * instances;
    gpt_query_1_kernel<<<2 * instances, 256, 0, stream>>>(
        gpt_query_weight, gpt_query_bias, normalized_0, gpt_query_1);

    float* gpt_key_2 = scratch + 1024LL * instances;
    gpt_key_2_kernel<<<2 * instances, 256, 0, stream>>>(
        gpt_key_weight, gpt_key_bias, normalized_0, gpt_key_2);

    float* gpt_value_3 = scratch + 1536LL * instances;
    gpt_value_3_kernel<<<2 * instances, 256, 0, stream>>>(
        gpt_value_weight, gpt_value_bias, normalized_0, gpt_value_3);

    float* causal_attention_4 = scratch + 2048LL * instances;
    causal_attention_4_kernel<<<2 * instances, 256, 0, stream>>>(
        gpt_query_1, gpt_key_2, gpt_value_3, causal_attention_4);

    float* gpt_projection_5 = scratch + 2560LL * instances;
    gpt_projection_5_kernel<<<2 * instances, 256, 0, stream>>>(
        gpt_projection_weight, gpt_projection_bias, causal_attention_4, gpt_projection_5);

    float* residual_6 = scratch + 3072LL * instances;
    residual_6_kernel<<<2 * instances, 256, 0, stream>>>(tokens, gpt_projection_5, residual_6);

    float* normalized_7 = scratch + 3584LL * instances;
    normalized_7_kernel<<<2 * instances, 256, 0, stream>>>(residual_6, normalized_7);

    float* gpt_up_8 = scratch + 4096LL * instances;
    gpt_up_8_kernel<<<4 * instances, 256, 0, stream>>>(
        gpt_up_weight, gpt_up_bias, normalized_7, gpt_up_8);

    float* gelu_9 = scratch + 5120LL * instances;
    gelu_9_kernel<<<4 * instances, 256, 0, stream>>>(gpt_up_8, gelu_9);

    float* gpt_down_10 = scratch + 6144LL * instances;
    gpt_down_10_kernel<<<2 * instances, 256, 0, stream>>>(
        gpt_down_weight, gpt_down_bias, gelu_9, gpt_down_10);

    float* residual_11 = output.fp32();
    residual_11_kernel<<<2 * instances, 256, 0, stream>>>(residual_6, gpt_down_10, residual_11);
    cudaFreeAsync(scratch, stream);
}
