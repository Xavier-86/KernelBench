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

__global__ void encoder_query_2_kernel(
    const float* encoder_query_weight,
    const float* encoder_query_bias,
    const float* normalized_1,
    float* encoder_query_2) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    encoder_query_weight += instance * 256;
    encoder_query_bias += instance * 16;
    normalized_1 += instance * 1024;
    encoder_query_2 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = encoder_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_1[row * 16 + k] * encoder_query_weight[col * 16 + k];
    encoder_query_2[i] = sum;
}

__global__ void encoder_key_3_kernel(
    const float* encoder_key_weight,
    const float* encoder_key_bias,
    const float* normalized_1,
    float* encoder_key_3) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    encoder_key_weight += instance * 256;
    encoder_key_bias += instance * 16;
    normalized_1 += instance * 1024;
    encoder_key_3 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = encoder_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_1[row * 16 + k] * encoder_key_weight[col * 16 + k];
    encoder_key_3[i] = sum;
}

__global__ void encoder_value_4_kernel(
    const float* encoder_value_weight,
    const float* encoder_value_bias,
    const float* normalized_1,
    float* encoder_value_4) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    encoder_value_weight += instance * 256;
    encoder_value_bias += instance * 16;
    normalized_1 += instance * 1024;
    encoder_value_4 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = encoder_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_1[row * 16 + k] * encoder_value_weight[col * 16 + k];
    encoder_value_4[i] = sum;
}

__global__ void full_attention_5_kernel(
    const float* encoder_query_2,
    const float* encoder_key_3,
    const float* encoder_value_4,
    float* full_attention_5) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    encoder_query_2 += instance * 1024;
    encoder_key_3 += instance * 1024;
    encoder_value_4 += instance * 1024;
    full_attention_5 += instance * 1024;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 64;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 64; ++j) {
        int key = query + (j - position) * 16;
        if (!(true)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += encoder_query_2[query + k] * encoder_key_3[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * encoder_value_4[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    full_attention_5[i] = sum / total;
}

__global__ void encoder_projection_6_kernel(
    const float* encoder_projection_weight,
    const float* encoder_projection_bias,
    const float* full_attention_5,
    float* encoder_projection_6) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    encoder_projection_weight += instance * 256;
    encoder_projection_bias += instance * 16;
    full_attention_5 += instance * 1024;
    encoder_projection_6 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = encoder_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += full_attention_5[row * 16 + k] * encoder_projection_weight[col * 16 + k];
    encoder_projection_6[i] = sum;
}

__global__ void residual_7_kernel(
    const float* embedded_0,
    const float* encoder_projection_6,
    float* residual_7) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    embedded_0 += instance * 1024;
    encoder_projection_6 += instance * 1024;
    residual_7 += instance * 1024;

    residual_7[i] = embedded_0[i] + encoder_projection_6[i];
}

__global__ void normalized_8_kernel(const float* residual_7, float* normalized_8) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_7 += instance * 1024;
    normalized_8 += instance * 1024;

    normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void encoder_up_9_kernel(
    const float* encoder_up_weight,
    const float* encoder_up_bias,
    const float* normalized_8,
    float* encoder_up_9) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    encoder_up_weight += instance * 512;
    encoder_up_bias += instance * 32;
    normalized_8 += instance * 1024;
    encoder_up_9 += instance * 2048;

    int row = i / 32, col = i % 32;
    float sum = encoder_up_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_8[row * 16 + k] * encoder_up_weight[col * 16 + k];
    encoder_up_9[i] = sum;
}

__global__ void gelu_10_kernel(const float* encoder_up_9, float* gelu_10) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    encoder_up_9 += instance * 2048;
    gelu_10 += instance * 2048;

    gelu_10[i] = gelu(encoder_up_9[i]);
}

__global__ void encoder_down_11_kernel(
    const float* encoder_down_weight,
    const float* encoder_down_bias,
    const float* gelu_10,
    float* encoder_down_11) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    encoder_down_weight += instance * 512;
    encoder_down_bias += instance * 16;
    gelu_10 += instance * 2048;
    encoder_down_11 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = encoder_down_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += gelu_10[row * 32 + k] * encoder_down_weight[col * 32 + k];
    encoder_down_11[i] = sum;
}

__global__ void residual_12_kernel(
    const float* residual_7,
    const float* encoder_down_11,
    float* residual_12) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_7 += instance * 1024;
    encoder_down_11 += instance * 1024;
    residual_12 += instance * 1024;

    residual_12[i] = residual_7[i] + encoder_down_11[i];
}

__global__ void shifted_ids_13_kernel(
    const int64_t* token_ids,
    const float* token_embedding,
    const float* position_embedding,
    float* shifted_ids_13) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    token_ids += instance * 64;
    token_embedding += instance * 1024;
    position_embedding += instance * 1024;
    shifted_ids_13 += instance * 1024;

    shifted_ids_13[i] = token_embedding[token_ids[i / 1024 * 64 + (i / 16 + 63) % 64] * 16 + i % 16] + position_embedding[i % 1024];
}

__global__ void normalized_14_kernel(const float* shifted_ids_13, float* normalized_14) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    shifted_ids_13 += instance * 1024;
    normalized_14 += instance * 1024;

    normalized_14[i] = normalize(shifted_ids_13 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void decoder_query_15_kernel(
    const float* decoder_query_weight,
    const float* decoder_query_bias,
    const float* normalized_14,
    float* decoder_query_15) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    decoder_query_weight += instance * 256;
    decoder_query_bias += instance * 16;
    normalized_14 += instance * 1024;
    decoder_query_15 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = decoder_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_14[row * 16 + k] * decoder_query_weight[col * 16 + k];
    decoder_query_15[i] = sum;
}

__global__ void decoder_key_16_kernel(
    const float* decoder_key_weight,
    const float* decoder_key_bias,
    const float* normalized_14,
    float* decoder_key_16) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    decoder_key_weight += instance * 256;
    decoder_key_bias += instance * 16;
    normalized_14 += instance * 1024;
    decoder_key_16 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = decoder_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_14[row * 16 + k] * decoder_key_weight[col * 16 + k];
    decoder_key_16[i] = sum;
}

__global__ void decoder_value_17_kernel(
    const float* decoder_value_weight,
    const float* decoder_value_bias,
    const float* normalized_14,
    float* decoder_value_17) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    decoder_value_weight += instance * 256;
    decoder_value_bias += instance * 16;
    normalized_14 += instance * 1024;
    decoder_value_17 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = decoder_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_14[row * 16 + k] * decoder_value_weight[col * 16 + k];
    decoder_value_17[i] = sum;
}

__global__ void causal_attention_18_kernel(
    const float* decoder_query_15,
    const float* decoder_key_16,
    const float* decoder_value_17,
    float* causal_attention_18) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    decoder_query_15 += instance * 1024;
    decoder_key_16 += instance * 1024;
    decoder_value_17 += instance * 1024;
    causal_attention_18 += instance * 1024;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 64;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 64; ++j) {
        int key = query + (j - position) * 16;
        if (!(j <= position)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += decoder_query_15[query + k] * decoder_key_16[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * decoder_value_17[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    causal_attention_18[i] = sum / total;
}

__global__ void decoder_projection_19_kernel(
    const float* decoder_projection_weight,
    const float* decoder_projection_bias,
    const float* causal_attention_18,
    float* decoder_projection_19) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    decoder_projection_weight += instance * 256;
    decoder_projection_bias += instance * 16;
    causal_attention_18 += instance * 1024;
    decoder_projection_19 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = decoder_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += causal_attention_18[row * 16 + k] * decoder_projection_weight[col * 16 + k];
    decoder_projection_19[i] = sum;
}

__global__ void residual_20_kernel(
    const float* shifted_ids_13,
    const float* decoder_projection_19,
    float* residual_20) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    shifted_ids_13 += instance * 1024;
    decoder_projection_19 += instance * 1024;
    residual_20 += instance * 1024;

    residual_20[i] = shifted_ids_13[i] + decoder_projection_19[i];
}

__global__ void normalized_21_kernel(const float* residual_20, float* normalized_21) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_20 += instance * 1024;
    normalized_21 += instance * 1024;

    normalized_21[i] = normalize(residual_20 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void cross_query_22_kernel(
    const float* cross_query_weight,
    const float* cross_query_bias,
    const float* normalized_21,
    float* cross_query_22) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    cross_query_weight += instance * 256;
    cross_query_bias += instance * 16;
    normalized_21 += instance * 1024;
    cross_query_22 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = cross_query_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_21[row * 16 + k] * cross_query_weight[col * 16 + k];
    cross_query_22[i] = sum;
}

__global__ void cross_key_23_kernel(
    const float* cross_key_weight,
    const float* cross_key_bias,
    const float* residual_12,
    float* cross_key_23) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    cross_key_weight += instance * 256;
    cross_key_bias += instance * 16;
    residual_12 += instance * 1024;
    cross_key_23 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = cross_key_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += residual_12[row * 16 + k] * cross_key_weight[col * 16 + k];
    cross_key_23[i] = sum;
}

__global__ void cross_value_24_kernel(
    const float* cross_value_weight,
    const float* cross_value_bias,
    const float* residual_12,
    float* cross_value_24) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    cross_value_weight += instance * 256;
    cross_value_bias += instance * 16;
    residual_12 += instance * 1024;
    cross_value_24 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = cross_value_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += residual_12[row * 16 + k] * cross_value_weight[col * 16 + k];
    cross_value_24[i] = sum;
}

__global__ void full_attention_25_kernel(
    const float* cross_query_22,
    const float* cross_key_23,
    const float* cross_value_24,
    float* full_attention_25) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    cross_query_22 += instance * 1024;
    cross_key_23 += instance * 1024;
    cross_value_24 += instance * 1024;
    full_attention_25 += instance * 1024;

    int feature = i % 8;
    int query = i - feature;
    int position = i / 16 % 64;
    float sum = 0;
    float peak = -__int_as_float(0x7f800000), total = 0;
    for (int j = 0; j < 64; ++j) {
        int key = query + (j - position) * 16;
        if (!(true)) continue;
        float score = 0;
        for (int k = 0; k < 8; ++k) score += cross_query_22[query + k] * cross_key_23[key + k];
        score *= rsqrtf(8.f);
        float next = fmaxf(peak, score);
        float factor = expf(peak - next);
        float weight = expf(score - next);
        sum = sum * factor + weight * cross_value_24[key + feature];
        total = total * factor + weight;
        peak = next;
    }
    full_attention_25[i] = sum / total;
}

__global__ void cross_projection_26_kernel(
    const float* cross_projection_weight,
    const float* cross_projection_bias,
    const float* full_attention_25,
    float* cross_projection_26) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    cross_projection_weight += instance * 256;
    cross_projection_bias += instance * 16;
    full_attention_25 += instance * 1024;
    cross_projection_26 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = cross_projection_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += full_attention_25[row * 16 + k] * cross_projection_weight[col * 16 + k];
    cross_projection_26[i] = sum;
}

__global__ void residual_27_kernel(
    const float* residual_20,
    const float* cross_projection_26,
    float* residual_27) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_20 += instance * 1024;
    cross_projection_26 += instance * 1024;
    residual_27 += instance * 1024;

    residual_27[i] = residual_20[i] + cross_projection_26[i];
}

__global__ void normalized_28_kernel(const float* residual_27, float* normalized_28) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_27 += instance * 1024;
    normalized_28 += instance * 1024;

    normalized_28[i] = normalize(residual_27 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void decoder_up_29_kernel(
    const float* decoder_up_weight,
    const float* decoder_up_bias,
    const float* normalized_28,
    float* decoder_up_29) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    decoder_up_weight += instance * 512;
    decoder_up_bias += instance * 32;
    normalized_28 += instance * 1024;
    decoder_up_29 += instance * 2048;

    int row = i / 32, col = i % 32;
    float sum = decoder_up_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_28[row * 16 + k] * decoder_up_weight[col * 16 + k];
    decoder_up_29[i] = sum;
}

__global__ void gelu_30_kernel(const float* decoder_up_29, float* gelu_30) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    decoder_up_29 += instance * 2048;
    gelu_30 += instance * 2048;

    gelu_30[i] = gelu(decoder_up_29[i]);
}

__global__ void decoder_down_31_kernel(
    const float* decoder_down_weight,
    const float* decoder_down_bias,
    const float* gelu_30,
    float* decoder_down_31) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    decoder_down_weight += instance * 512;
    decoder_down_bias += instance * 16;
    gelu_30 += instance * 2048;
    decoder_down_31 += instance * 1024;

    int row = i / 16, col = i % 16;
    float sum = decoder_down_bias[col];
    for (int k = 0; k < 32; ++k)
        sum += gelu_30[row * 32 + k] * decoder_down_weight[col * 32 + k];
    decoder_down_31[i] = sum;
}

__global__ void residual_32_kernel(
    const float* residual_27,
    const float* decoder_down_31,
    float* residual_32) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_27 += instance * 1024;
    decoder_down_31 += instance * 1024;
    residual_32 += instance * 1024;

    residual_32[i] = residual_27[i] + decoder_down_31[i];
}

__global__ void normalized_33_kernel(const float* residual_32, float* normalized_33) {
    int64_t instance = blockIdx.x / 4;
    int i = (blockIdx.x % 4) * blockDim.x + threadIdx.x;
    residual_32 += instance * 1024;
    normalized_33 += instance * 1024;

    normalized_33[i] = normalize(residual_32 + (i / 16) * 16, 16, i % 16, 1e-5f);
}

__global__ void logits_34_kernel(
    const float* logits_weight,
    const float* logits_bias,
    const float* normalized_33,
    float* logits_34) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    logits_weight += instance * 1024;
    logits_bias += instance * 64;
    normalized_33 += instance * 1024;
    logits_34 += instance * 4096;

    int row = i / 64, col = i % 64;
    float sum = logits_bias[col];
    for (int k = 0; k < 16; ++k)
        sum += normalized_33[row * 16 + k] * logits_weight[col * 16 + k];
    logits_34[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    const int64_t* token_ids = static_cast<const int64_t*>(inputs[0].data);
    const float* token_embedding = inputs[1].fp32();
    const float* position_embedding = inputs[2].fp32();
    const float* encoder_query_weight = inputs[3].fp32();
    const float* encoder_query_bias = inputs[4].fp32();
    const float* encoder_key_weight = inputs[5].fp32();
    const float* encoder_key_bias = inputs[6].fp32();
    const float* encoder_value_weight = inputs[7].fp32();
    const float* encoder_value_bias = inputs[8].fp32();
    const float* encoder_projection_weight = inputs[9].fp32();
    const float* encoder_projection_bias = inputs[10].fp32();
    const float* encoder_up_weight = inputs[11].fp32();
    const float* encoder_up_bias = inputs[12].fp32();
    const float* encoder_down_weight = inputs[13].fp32();
    const float* encoder_down_bias = inputs[14].fp32();
    const float* decoder_query_weight = inputs[15].fp32();
    const float* decoder_query_bias = inputs[16].fp32();
    const float* decoder_key_weight = inputs[17].fp32();
    const float* decoder_key_bias = inputs[18].fp32();
    const float* decoder_value_weight = inputs[19].fp32();
    const float* decoder_value_bias = inputs[20].fp32();
    const float* decoder_projection_weight = inputs[21].fp32();
    const float* decoder_projection_bias = inputs[22].fp32();
    const float* cross_query_weight = inputs[23].fp32();
    const float* cross_query_bias = inputs[24].fp32();
    const float* cross_key_weight = inputs[25].fp32();
    const float* cross_key_bias = inputs[26].fp32();
    const float* cross_value_weight = inputs[27].fp32();
    const float* cross_value_bias = inputs[28].fp32();
    const float* cross_projection_weight = inputs[29].fp32();
    const float* cross_projection_bias = inputs[30].fp32();
    const float* decoder_up_weight = inputs[31].fp32();
    const float* decoder_up_bias = inputs[32].fp32();
    const float* decoder_down_weight = inputs[33].fp32();
    const float* decoder_down_bias = inputs[34].fp32();
    const float* logits_weight = inputs[35].fp32();
    const float* logits_bias = inputs[36].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 38912 * instances, stream) != cudaSuccess)
        return;

    float* embedded_0 = scratch;
    embedded_0_kernel<<<4 * instances, 256, 0, stream>>>(
        token_ids, token_embedding, position_embedding, embedded_0);

    float* normalized_1 = scratch + 1024LL * instances;
    normalized_1_kernel<<<4 * instances, 256, 0, stream>>>(embedded_0, normalized_1);

    float* encoder_query_2 = scratch + 2048LL * instances;
    encoder_query_2_kernel<<<4 * instances, 256, 0, stream>>>(
        encoder_query_weight, encoder_query_bias, normalized_1, encoder_query_2);

    float* encoder_key_3 = scratch + 3072LL * instances;
    encoder_key_3_kernel<<<4 * instances, 256, 0, stream>>>(
        encoder_key_weight, encoder_key_bias, normalized_1, encoder_key_3);

    float* encoder_value_4 = scratch + 4096LL * instances;
    encoder_value_4_kernel<<<4 * instances, 256, 0, stream>>>(
        encoder_value_weight, encoder_value_bias, normalized_1, encoder_value_4);

    float* full_attention_5 = scratch + 5120LL * instances;
    full_attention_5_kernel<<<4 * instances, 256, 0, stream>>>(
        encoder_query_2, encoder_key_3, encoder_value_4, full_attention_5);

    float* encoder_projection_6 = scratch + 6144LL * instances;
    encoder_projection_6_kernel<<<4 * instances, 256, 0, stream>>>(
        encoder_projection_weight, encoder_projection_bias, full_attention_5, encoder_projection_6);

    float* residual_7 = scratch + 7168LL * instances;
    residual_7_kernel<<<4 * instances, 256, 0, stream>>>(
        embedded_0, encoder_projection_6, residual_7);

    float* normalized_8 = scratch + 8192LL * instances;
    normalized_8_kernel<<<4 * instances, 256, 0, stream>>>(residual_7, normalized_8);

    float* encoder_up_9 = scratch + 9216LL * instances;
    encoder_up_9_kernel<<<8 * instances, 256, 0, stream>>>(
        encoder_up_weight, encoder_up_bias, normalized_8, encoder_up_9);

    float* gelu_10 = scratch + 11264LL * instances;
    gelu_10_kernel<<<8 * instances, 256, 0, stream>>>(encoder_up_9, gelu_10);

    float* encoder_down_11 = scratch + 13312LL * instances;
    encoder_down_11_kernel<<<4 * instances, 256, 0, stream>>>(
        encoder_down_weight, encoder_down_bias, gelu_10, encoder_down_11);

    float* residual_12 = scratch + 14336LL * instances;
    residual_12_kernel<<<4 * instances, 256, 0, stream>>>(
        residual_7, encoder_down_11, residual_12);

    float* shifted_ids_13 = scratch + 15360LL * instances;
    shifted_ids_13_kernel<<<4 * instances, 256, 0, stream>>>(
        token_ids, token_embedding, position_embedding, shifted_ids_13);

    float* normalized_14 = scratch + 16384LL * instances;
    normalized_14_kernel<<<4 * instances, 256, 0, stream>>>(shifted_ids_13, normalized_14);

    float* decoder_query_15 = scratch + 17408LL * instances;
    decoder_query_15_kernel<<<4 * instances, 256, 0, stream>>>(
        decoder_query_weight, decoder_query_bias, normalized_14, decoder_query_15);

    float* decoder_key_16 = scratch + 18432LL * instances;
    decoder_key_16_kernel<<<4 * instances, 256, 0, stream>>>(
        decoder_key_weight, decoder_key_bias, normalized_14, decoder_key_16);

    float* decoder_value_17 = scratch + 19456LL * instances;
    decoder_value_17_kernel<<<4 * instances, 256, 0, stream>>>(
        decoder_value_weight, decoder_value_bias, normalized_14, decoder_value_17);

    float* causal_attention_18 = scratch + 20480LL * instances;
    causal_attention_18_kernel<<<4 * instances, 256, 0, stream>>>(
        decoder_query_15, decoder_key_16, decoder_value_17, causal_attention_18);

    float* decoder_projection_19 = scratch + 21504LL * instances;
    decoder_projection_19_kernel<<<4 * instances, 256, 0, stream>>>(
        decoder_projection_weight, decoder_projection_bias, causal_attention_18, decoder_projection_19);

    float* residual_20 = scratch + 22528LL * instances;
    residual_20_kernel<<<4 * instances, 256, 0, stream>>>(
        shifted_ids_13, decoder_projection_19, residual_20);

    float* normalized_21 = scratch + 23552LL * instances;
    normalized_21_kernel<<<4 * instances, 256, 0, stream>>>(residual_20, normalized_21);

    float* cross_query_22 = scratch + 24576LL * instances;
    cross_query_22_kernel<<<4 * instances, 256, 0, stream>>>(
        cross_query_weight, cross_query_bias, normalized_21, cross_query_22);

    float* cross_key_23 = scratch + 25600LL * instances;
    cross_key_23_kernel<<<4 * instances, 256, 0, stream>>>(
        cross_key_weight, cross_key_bias, residual_12, cross_key_23);

    float* cross_value_24 = scratch + 26624LL * instances;
    cross_value_24_kernel<<<4 * instances, 256, 0, stream>>>(
        cross_value_weight, cross_value_bias, residual_12, cross_value_24);

    float* full_attention_25 = scratch + 27648LL * instances;
    full_attention_25_kernel<<<4 * instances, 256, 0, stream>>>(
        cross_query_22, cross_key_23, cross_value_24, full_attention_25);

    float* cross_projection_26 = scratch + 28672LL * instances;
    cross_projection_26_kernel<<<4 * instances, 256, 0, stream>>>(
        cross_projection_weight, cross_projection_bias, full_attention_25, cross_projection_26);

    float* residual_27 = scratch + 29696LL * instances;
    residual_27_kernel<<<4 * instances, 256, 0, stream>>>(
        residual_20, cross_projection_26, residual_27);

    float* normalized_28 = scratch + 30720LL * instances;
    normalized_28_kernel<<<4 * instances, 256, 0, stream>>>(residual_27, normalized_28);

    float* decoder_up_29 = scratch + 31744LL * instances;
    decoder_up_29_kernel<<<8 * instances, 256, 0, stream>>>(
        decoder_up_weight, decoder_up_bias, normalized_28, decoder_up_29);

    float* gelu_30 = scratch + 33792LL * instances;
    gelu_30_kernel<<<8 * instances, 256, 0, stream>>>(decoder_up_29, gelu_30);

    float* decoder_down_31 = scratch + 35840LL * instances;
    decoder_down_31_kernel<<<4 * instances, 256, 0, stream>>>(
        decoder_down_weight, decoder_down_bias, gelu_30, decoder_down_31);

    float* residual_32 = scratch + 36864LL * instances;
    residual_32_kernel<<<4 * instances, 256, 0, stream>>>(
        residual_27, decoder_down_31, residual_32);

    float* normalized_33 = scratch + 37888LL * instances;
    normalized_33_kernel<<<4 * instances, 256, 0, stream>>>(residual_32, normalized_33);

    float* logits_34 = output.fp32();
    logits_34_kernel<<<16 * instances, 256, 0, stream>>>(
        logits_weight, logits_bias, normalized_33, logits_34);
    cudaFreeAsync(scratch, stream);
}
