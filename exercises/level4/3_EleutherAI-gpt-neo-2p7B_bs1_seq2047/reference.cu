#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* token_ids = static_cast<const int64_t*>(inputs[0].data);
    const auto* token_embedding = inputs[1].fp32();
    const auto* position_embedding = inputs[2].fp32();
    const auto* global_layer_query_weight = inputs[3].fp32();
    const auto* global_layer_query_bias = inputs[4].fp32();
    const auto* global_layer_key_weight = inputs[5].fp32();
    const auto* global_layer_key_bias = inputs[6].fp32();
    const auto* global_layer_value_weight = inputs[7].fp32();
    const auto* global_layer_value_bias = inputs[8].fp32();
    const auto* global_layer_projection_weight = inputs[9].fp32();
    const auto* global_layer_projection_bias = inputs[10].fp32();
    const auto* global_layer_up_weight = inputs[11].fp32();
    const auto* global_layer_up_bias = inputs[12].fp32();
    const auto* global_layer_down_weight = inputs[13].fp32();
    const auto* global_layer_down_bias = inputs[14].fp32();
    const auto* layer_query_weight = inputs[15].fp32();
    const auto* layer_query_bias = inputs[16].fp32();
    const auto* layer_key_weight = inputs[17].fp32();
    const auto* layer_key_bias = inputs[18].fp32();
    const auto* layer_value_weight = inputs[19].fp32();
    const auto* layer_value_bias = inputs[20].fp32();
    const auto* layer_projection_weight = inputs[21].fp32();
    const auto* layer_projection_bias = inputs[22].fp32();
    const auto* layer_up_weight = inputs[23].fp32();
    const auto* layer_up_bias = inputs[24].fp32();
    const auto* layer_down_weight = inputs[25].fp32();
    const auto* layer_down_bias = inputs[26].fp32();
    const auto* logits_weight = inputs[27].fp32();
    const auto* logits_bias = inputs[28].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 30720 * sizeof(float), stream) != cudaSuccess) return;

    float* embedded_0 = scratch + 0;
    parallel_for(1024, stream, [=] __device__ (int i) {
        embedded_0[i] = token_embedding[token_ids[i / 16] * 16 + i % 16] + position_embedding[i % 1024];
    });

    float* normalized_1 = scratch + 1024;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_1[i] = normalize(embedded_0 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* global_layer_query_2 = scratch + 2048;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * global_layer_query_weight[col * 16 + k];
        global_layer_query_2[i] = sum;
    });

    float* global_layer_key_3 = scratch + 3072;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * global_layer_key_weight[col * 16 + k];
        global_layer_key_3[i] = sum;
    });

    float* global_layer_value_4 = scratch + 4096;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * global_layer_value_weight[col * 16 + k];
        global_layer_value_4[i] = sum;
    });

    float* causal_attention_5 = scratch + 5120;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 64;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
        for (int j = 0; j < 64; ++j) {
            int key = query + (j - position) * 16;
            if (!(j <= position)) continue;
            float score = 0;
            for (int k = 0; k < 8; ++k) score += global_layer_query_2[query + k] * global_layer_key_3[key + k];
            score *= rsqrtf(8.f);
            float next = fmaxf(peak, score);
            float factor = expf(peak - next);
            float weight = expf(score - next);
            sum = sum * factor + weight * global_layer_value_4[key + feature];
            total = total * factor + weight;
            peak = next;
        }
        causal_attention_5[i] = sum / total;
    });

    float* global_layer_projection_6 = scratch + 6144;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_5[row * 16 + k] * global_layer_projection_weight[col * 16 + k];
        global_layer_projection_6[i] = sum;
    });

    float* residual_7 = scratch + 7168;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_7[i] = embedded_0[i] + global_layer_projection_6[i];
    });

    float* normalized_8 = scratch + 8192;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* global_layer_up_9 = scratch + 9216;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = global_layer_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_8[row * 16 + k] * global_layer_up_weight[col * 16 + k];
        global_layer_up_9[i] = sum;
    });

    float* gelu_10 = scratch + 11264;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_10[i] = gelu(global_layer_up_9[i]);
    });

    float* global_layer_down_11 = scratch + 13312;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_10[row * 32 + k] * global_layer_down_weight[col * 32 + k];
        global_layer_down_11[i] = sum;
    });

    float* residual_12 = scratch + 14336;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_12[i] = residual_7[i] + global_layer_down_11[i];
    });

    float* normalized_13 = scratch + 15360;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_13[i] = normalize(residual_12 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* layer_query_14 = scratch + 16384;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * layer_query_weight[col * 16 + k];
        layer_query_14[i] = sum;
    });

    float* layer_key_15 = scratch + 17408;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * layer_key_weight[col * 16 + k];
        layer_key_15[i] = sum;
    });

    float* layer_value_16 = scratch + 18432;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * layer_value_weight[col * 16 + k];
        layer_value_16[i] = sum;
    });

    float* local_attention_17 = scratch + 19456;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 64;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
        for (int j = 0; j < 64; ++j) {
            int key = query + (j - position) * 16;
            if (!(j <= position && j > position - 8)) continue;
            float score = 0;
            for (int k = 0; k < 8; ++k) score += layer_query_14[query + k] * layer_key_15[key + k];
            score *= rsqrtf(8.f);
            float next = fmaxf(peak, score);
            float factor = expf(peak - next);
            float weight = expf(score - next);
            sum = sum * factor + weight * layer_value_16[key + feature];
            total = total * factor + weight;
            peak = next;
        }
        local_attention_17[i] = sum / total;
    });

    float* layer_projection_18 = scratch + 20480;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += local_attention_17[row * 16 + k] * layer_projection_weight[col * 16 + k];
        layer_projection_18[i] = sum;
    });

    float* residual_19 = scratch + 21504;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_19[i] = residual_12[i] + layer_projection_18[i];
    });

    float* normalized_20 = scratch + 22528;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_20[i] = normalize(residual_19 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* layer_up_21 = scratch + 23552;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = layer_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_20[row * 16 + k] * layer_up_weight[col * 16 + k];
        layer_up_21[i] = sum;
    });

    float* gelu_22 = scratch + 25600;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_22[i] = gelu(layer_up_21[i]);
    });

    float* layer_down_23 = scratch + 27648;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_22[row * 32 + k] * layer_down_weight[col * 32 + k];
        layer_down_23[i] = sum;
    });

    float* residual_24 = scratch + 28672;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_24[i] = residual_19[i] + layer_down_23[i];
    });

    float* normalized_25 = scratch + 29696;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_25[i] = normalize(residual_24 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* logits_26 = output.fp32();
    parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = logits_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_25[row * 16 + k] * logits_weight[col * 16 + k];
        logits_26[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
