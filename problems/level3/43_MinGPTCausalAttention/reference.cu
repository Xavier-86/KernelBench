#include "problem.cuh"

__global__ void self_query_0_kernel(
    const float* tokens,
    const float* self_query_weight,
    const float* self_query_bias,
    float* self_query_0) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens += instance * 512;
    self_query_weight += instance * 256;
    self_query_bias += instance * 16;
    self_query_0 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = self_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += tokens[row * 16 + k] * self_query_weight[col * 16 + k];
    self_query_0[i] = sum;
}

__global__ void self_key_1_kernel(
    const float* tokens,
    const float* self_key_weight,
    const float* self_key_bias,
    float* self_key_1) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens += instance * 512;
    self_key_weight += instance * 256;
    self_key_bias += instance * 16;
    self_key_1 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = self_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += tokens[row * 16 + k] * self_key_weight[col * 16 + k];
    self_key_1[i] = sum;
}

__global__ void self_value_2_kernel(
    const float* tokens,
    const float* self_value_weight,
    const float* self_value_bias,
    float* self_value_2) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    tokens += instance * 512;
    self_value_weight += instance * 256;
    self_value_bias += instance * 16;
    self_value_2 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = self_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += tokens[row * 16 + k] * self_value_weight[col * 16 + k];
    self_value_2[i] = sum;
}

__global__ void causal_attention_3_kernel(
    const float* self_query_0,
    const float* self_key_1,
    const float* self_value_2,
    float* causal_attention_3) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    self_query_0 += instance * 512;
    self_key_1 += instance * 512;
    self_value_2 += instance * 512;
    causal_attention_3 += instance * 512;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 16;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 16; ++j) {
        int key = query + (j - position) * 16;
        if (!(j <= position)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += self_query_0[query + k] * self_key_1[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * self_value_2[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    causal_attention_3[i] = sum / total;
}

__global__ void self_projection_4_kernel(
    const float* self_projection_weight,
    const float* self_projection_bias,
    const float* causal_attention_3,
    float* self_projection_4) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    self_projection_weight += instance * 256;
    self_projection_bias += instance * 16;
    causal_attention_3 += instance * 512;
    self_projection_4 += instance * 512;

    int row = i / 16, col = i % 16;
    float sum = self_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += causal_attention_3[row * 16 + k] * self_projection_weight[col * 16 + k];
    self_projection_4[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const float* tokens = inputs[0].fp32();
    const float* self_query_weight = inputs[1].fp32();
    const float* self_query_bias = inputs[2].fp32();
    const float* self_key_weight = inputs[3].fp32();
    const float* self_key_bias = inputs[4].fp32();
    const float* self_value_weight = inputs[5].fp32();
    const float* self_value_bias = inputs[6].fp32();
    const float* self_projection_weight = inputs[7].fp32();
    const float* self_projection_bias = inputs[8].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 2048 * instances, stream) != cudaSuccess)
        return;

    float* self_query_0 = scratch;
    self_query_0_kernel<<<2 * instances, 256, 0, stream>>>(
        tokens, self_query_weight, self_query_bias, self_query_0);

    float* self_key_1 = scratch + 512LL * instances;
    self_key_1_kernel<<<2 * instances, 256, 0, stream>>>(
        tokens, self_key_weight, self_key_bias, self_key_1);

    float* self_value_2 = scratch + 1024LL * instances;
    self_value_2_kernel<<<2 * instances, 256, 0, stream>>>(
        tokens, self_value_weight, self_value_bias, self_value_2);

    float* causal_attention_3 = scratch + 1536LL * instances;
    causal_attention_3_kernel<<<2 * instances, 256, 0, stream>>>(
        self_query_0, self_key_1, self_value_2, causal_attention_3);

    float* self_projection_4 = output.fp32();
    self_projection_4_kernel<<<2 * instances, 256, 0, stream>>>(
        self_projection_weight, self_projection_bias, causal_attention_3, self_projection_4);
    cudaFreeAsync(scratch, stream);
}
