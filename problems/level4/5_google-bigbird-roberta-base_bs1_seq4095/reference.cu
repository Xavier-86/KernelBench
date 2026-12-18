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

__global__ void embedded_0_kernel(
    const int64_t* token_ids,
    const float* token_embedding,
    const float* position_embedding,
    float* embedded_0) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    token_ids += instance * 64;
    token_embedding += instance * 1024;
    position_embedding += instance * 1024;
    embedded_0 += instance * 1024;

    embedded_0[i] = token_embedding[token_ids[i / 16] * 16 + i % 16] + position_embedding[i % 1024];
}

__global__ void normalized_1_kernel(const float* embedded_0, float* normalized_1) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    embedded_0 += instance * 1024;
    normalized_1 += instance * 1024;

    normalized_1[i] = normalize(embedded_0 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void layer_query_2_kernel(
    const float* layer_query_weight,
    const float* layer_query_bias,
    const float* normalized_1,
    float* layer_query_2) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    layer_query_weight += instance * 256;
    layer_query_bias += instance * 16;
    normalized_1 += instance * 1024;
    layer_query_2 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = layer_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_1[row * 16 + k] * layer_query_weight[col * 16 + k];
    layer_query_2[i] = sum;
}

__global__ void layer_key_3_kernel(
    const float* layer_key_weight,
    const float* layer_key_bias,
    const float* normalized_1,
    float* layer_key_3) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    layer_key_weight += instance * 256;
    layer_key_bias += instance * 16;
    normalized_1 += instance * 1024;
    layer_key_3 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = layer_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_1[row * 16 + k] * layer_key_weight[col * 16 + k];
    layer_key_3[i] = sum;
}

__global__ void layer_value_4_kernel(
    const float* layer_value_weight,
    const float* layer_value_bias,
    const float* normalized_1,
    float* layer_value_4) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    layer_value_weight += instance * 256;
    layer_value_bias += instance * 16;
    normalized_1 += instance * 1024;
    layer_value_4 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = layer_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_1[row * 16 + k] * layer_value_weight[col * 16 + k];
    layer_value_4[i] = sum;
}

__global__ void sparse_attention_5_kernel(
    const float* layer_query_2,
    const float* layer_key_3,
    const float* layer_value_4,
    float* sparse_attention_5) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    layer_query_2 += instance * 1024;
    layer_key_3 += instance * 1024;
    layer_value_4 += instance * 1024;
    sparse_attention_5 += instance * 1024;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 64;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 64; ++j) {
        int key = query + (j - position) * 16;
        if (!(abs(j - position) <= 2 || j == 0 || position == 0 || j == (position * 7 + 3) % 64)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += layer_query_2[query + k] * layer_key_3[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * layer_value_4[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    sparse_attention_5[i] = sum / total;
}

__global__ void layer_projection_6_kernel(
    const float* layer_projection_weight,
    const float* layer_projection_bias,
    const float* sparse_attention_5,
    float* layer_projection_6) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    layer_projection_weight += instance * 256;
    layer_projection_bias += instance * 16;
    sparse_attention_5 += instance * 1024;
    layer_projection_6 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = layer_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += sparse_attention_5[row * 16 + k] * layer_projection_weight[col * 16 + k];
    layer_projection_6[i] = sum;
}

__global__ void residual_7_kernel(
    const float* embedded_0,
    const float* layer_projection_6,
    float* residual_7) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    embedded_0 += instance * 1024;
    layer_projection_6 += instance * 1024;
    residual_7 += instance * 1024;

    residual_7[i] = embedded_0[i] + layer_projection_6[i];
}

__global__ void normalized_8_kernel(const float* residual_7, float* normalized_8) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_7 += instance * 1024;
    normalized_8 += instance * 1024;

    normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void layer_up_9_kernel(
    const float* layer_up_weight,
    const float* layer_up_bias,
    const float* normalized_8,
    float* layer_up_9) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    layer_up_weight += instance * 512;
    layer_up_bias += instance * 32;
    normalized_8 += instance * 1024;
    layer_up_9 += instance * 2048;

    int row = i / 32, col = i % 32;
    float sum = layer_up_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_8[row * 16 + k] * layer_up_weight[col * 16 + k];
    layer_up_9[i] = sum;
}

__global__ void gelu_10_kernel(const float* layer_up_9, float* gelu_10) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    layer_up_9 += instance * 2048;
    gelu_10 += instance * 2048;

    gelu_10[i] = gelu(layer_up_9[i]);
}

__global__ void layer_down_11_kernel(
    const float* layer_down_weight,
    const float* layer_down_bias,
    const float* gelu_10,
    float* layer_down_11) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    layer_down_weight += instance * 512;
    layer_down_bias += instance * 16;
    gelu_10 += instance * 2048;
    layer_down_11 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = layer_down_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += gelu_10[row * 32 + k] * layer_down_weight[col * 32 + k];
    layer_down_11[i] = sum;
}

__global__ void residual_12_kernel(
    const float* residual_7,
    const float* layer_down_11,
    float* residual_12) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_7 += instance * 1024;
    layer_down_11 += instance * 1024;
    residual_12 += instance * 1024;

    residual_12[i] = residual_7[i] + layer_down_11[i];
}

__global__ void normalized_13_kernel(const float* residual_12, float* normalized_13) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_12 += instance * 1024;
    normalized_13 += instance * 1024;

    normalized_13[i] = normalize(residual_12 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void logits_14_kernel(
    const float* logits_weight,
    const float* logits_bias,
    const float* normalized_13,
    float* logits_14) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    logits_weight += instance * 1024;
    logits_bias += instance * 64;
    normalized_13 += instance * 1024;
    logits_14 += instance * 4096;

    int row = i / 64, col = i % 64;
    float sum = logits_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_13[row * 16 + k] * logits_weight[col * 16 + k];
    logits_14[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const int64_t* token_ids = static_cast<const int64_t*>(inputs[0].data);
    const float* token_embedding = inputs[1].fp32();
    const float* position_embedding = inputs[2].fp32();
    const float* layer_query_weight = inputs[3].fp32();
    const float* layer_query_bias = inputs[4].fp32();
    const float* layer_key_weight = inputs[5].fp32();
    const float* layer_key_bias = inputs[6].fp32();
    const float* layer_value_weight = inputs[7].fp32();
    const float* layer_value_bias = inputs[8].fp32();
    const float* layer_projection_weight = inputs[9].fp32();
    const float* layer_projection_bias = inputs[10].fp32();
    const float* layer_up_weight = inputs[11].fp32();
    const float* layer_up_bias = inputs[12].fp32();
    const float* layer_down_weight = inputs[13].fp32();
    const float* layer_down_bias = inputs[14].fp32();
    const float* logits_weight = inputs[15].fp32();
    const float* logits_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 16384 * instances, stream) != cudaSuccess)
        return;

    float* embedded_0 = scratch;
    embedded_0_kernel<<<4 * instances, 256, 0, stream>>>(
        token_ids, token_embedding, position_embedding, embedded_0);

    float* normalized_1 = scratch + 1024LL * instances;
    normalized_1_kernel<<<4 * instances, 256, 0, stream>>>(embedded_0, normalized_1);

    float* layer_query_2 = scratch + 2048LL * instances;
    layer_query_2_kernel<<<4 * instances, 256, 0, stream>>>(
        layer_query_weight, layer_query_bias, normalized_1, layer_query_2);

    float* layer_key_3 = scratch + 3072LL * instances;
    layer_key_3_kernel<<<4 * instances, 256, 0, stream>>>(
        layer_key_weight, layer_key_bias, normalized_1, layer_key_3);

    float* layer_value_4 = scratch + 4096LL * instances;
    layer_value_4_kernel<<<4 * instances, 256, 0, stream>>>(
        layer_value_weight, layer_value_bias, normalized_1, layer_value_4);

    float* sparse_attention_5 = scratch + 5120LL * instances;
    sparse_attention_5_kernel<<<4 * instances, 256, 0, stream>>>(
        layer_query_2, layer_key_3, layer_value_4, sparse_attention_5);

    float* layer_projection_6 = scratch + 6144LL * instances;
    layer_projection_6_kernel<<<4 * instances, 256, 0, stream>>>(
        layer_projection_weight, layer_projection_bias, sparse_attention_5, layer_projection_6);

    float* residual_7 = scratch + 7168LL * instances;
    residual_7_kernel<<<4 * instances, 256, 0, stream>>>(
        embedded_0, layer_projection_6, residual_7);

    float* normalized_8 = scratch + 8192LL * instances;
    normalized_8_kernel<<<4 * instances, 256, 0, stream>>>(residual_7, normalized_8);

    float* layer_up_9 = scratch + 9216LL * instances;
    layer_up_9_kernel<<<8 * instances, 256, 0, stream>>>(
        layer_up_weight, layer_up_bias, normalized_8, layer_up_9);

    float* gelu_10 = scratch + 11264LL * instances;
    gelu_10_kernel<<<8 * instances, 256, 0, stream>>>(layer_up_9, gelu_10);

    float* layer_down_11 = scratch + 13312LL * instances;
    layer_down_11_kernel<<<4 * instances, 256, 0, stream>>>(
        layer_down_weight, layer_down_bias, gelu_10, layer_down_11);

    float* residual_12 = scratch + 14336LL * instances;
    residual_12_kernel<<<4 * instances, 256, 0, stream>>>(residual_7, layer_down_11, residual_12);

    float* normalized_13 = scratch + 15360LL * instances;
    normalized_13_kernel<<<4 * instances, 256, 0, stream>>>(residual_12, normalized_13);

    float* logits_14 = output.fp32();
    logits_14_kernel<<<16 * instances, 256, 0, stream>>>(
        logits_weight, logits_bias, normalized_13, logits_14);
    cudaFreeAsync(scratch, stream);
}
