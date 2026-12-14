#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* token_ids = static_cast<const int64_t*>(inputs[0].data);
    const auto* token_embedding = inputs[1].fp32();
    const auto* position_embedding = inputs[2].fp32();
    const auto* encoder_query_weight = inputs[3].fp32();
    const auto* encoder_query_bias = inputs[4].fp32();
    const auto* encoder_key_weight = inputs[5].fp32();
    const auto* encoder_key_bias = inputs[6].fp32();
    const auto* encoder_value_weight = inputs[7].fp32();
    const auto* encoder_value_bias = inputs[8].fp32();
    const auto* encoder_projection_weight = inputs[9].fp32();
    const auto* encoder_projection_bias = inputs[10].fp32();
    const auto* encoder_up_weight = inputs[11].fp32();
    const auto* encoder_up_bias = inputs[12].fp32();
    const auto* encoder_down_weight = inputs[13].fp32();
    const auto* encoder_down_bias = inputs[14].fp32();
    const auto* decoder_query_weight = inputs[15].fp32();
    const auto* decoder_query_bias = inputs[16].fp32();
    const auto* decoder_key_weight = inputs[17].fp32();
    const auto* decoder_key_bias = inputs[18].fp32();
    const auto* decoder_value_weight = inputs[19].fp32();
    const auto* decoder_value_bias = inputs[20].fp32();
    const auto* decoder_projection_weight = inputs[21].fp32();
    const auto* decoder_projection_bias = inputs[22].fp32();
    const auto* cross_query_weight = inputs[23].fp32();
    const auto* cross_query_bias = inputs[24].fp32();
    const auto* cross_key_weight = inputs[25].fp32();
    const auto* cross_key_bias = inputs[26].fp32();
    const auto* cross_value_weight = inputs[27].fp32();
    const auto* cross_value_bias = inputs[28].fp32();
    const auto* cross_projection_weight = inputs[29].fp32();
    const auto* cross_projection_bias = inputs[30].fp32();
    const auto* decoder_up_weight = inputs[31].fp32();
    const auto* decoder_up_bias = inputs[32].fp32();
    const auto* decoder_down_weight = inputs[33].fp32();
    const auto* decoder_down_bias = inputs[34].fp32();
    const auto* logits_weight = inputs[35].fp32();
    const auto* logits_bias = inputs[36].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 38912 * sizeof(float), stream) != cudaSuccess) return;

    float* embedded_0 = scratch + 0;
    parallel_for(1024, stream, [=] __device__ (int i) {
        embedded_0[i] = token_embedding[token_ids[i / 16] * 16 + i % 16] + position_embedding[i % 1024];
    });

    float* normalized_1 = scratch + 1024;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_1[i] = normalize(embedded_0 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* encoder_query_2 = scratch + 2048;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * encoder_query_weight[col * 16 + k];
        encoder_query_2[i] = sum;
    });

    float* encoder_key_3 = scratch + 3072;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * encoder_key_weight[col * 16 + k];
        encoder_key_3[i] = sum;
    });

    float* encoder_value_4 = scratch + 4096;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * encoder_value_weight[col * 16 + k];
        encoder_value_4[i] = sum;
    });

    float* full_attention_5 = scratch + 5120;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 64;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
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
    });

    float* encoder_projection_6 = scratch + 6144;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_5[row * 16 + k] * encoder_projection_weight[col * 16 + k];
        encoder_projection_6[i] = sum;
    });

    float* residual_7 = scratch + 7168;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_7[i] = embedded_0[i] + encoder_projection_6[i];
    });

    float* normalized_8 = scratch + 8192;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* encoder_up_9 = scratch + 9216;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = encoder_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_8[row * 16 + k] * encoder_up_weight[col * 16 + k];
        encoder_up_9[i] = sum;
    });

    float* gelu_10 = scratch + 11264;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_10[i] = gelu(encoder_up_9[i]);
    });

    float* encoder_down_11 = scratch + 13312;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_10[row * 32 + k] * encoder_down_weight[col * 32 + k];
        encoder_down_11[i] = sum;
    });

    float* residual_12 = scratch + 14336;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_12[i] = residual_7[i] + encoder_down_11[i];
    });

    float* shifted_ids_13 = scratch + 15360;
    parallel_for(1024, stream, [=] __device__ (int i) {
        shifted_ids_13[i] = token_embedding[token_ids[i / 1024 * 64 + (i / 16 + 63) % 64] * 16 + i % 16] + position_embedding[i % 1024];
    });

    float* normalized_14 = scratch + 16384;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_14[i] = normalize(shifted_ids_13 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* decoder_query_15 = scratch + 17408;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_14[row * 16 + k] * decoder_query_weight[col * 16 + k];
        decoder_query_15[i] = sum;
    });

    float* decoder_key_16 = scratch + 18432;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_14[row * 16 + k] * decoder_key_weight[col * 16 + k];
        decoder_key_16[i] = sum;
    });

    float* decoder_value_17 = scratch + 19456;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_14[row * 16 + k] * decoder_value_weight[col * 16 + k];
        decoder_value_17[i] = sum;
    });

    float* causal_attention_18 = scratch + 20480;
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
    });

    float* decoder_projection_19 = scratch + 21504;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_18[row * 16 + k] * decoder_projection_weight[col * 16 + k];
        decoder_projection_19[i] = sum;
    });

    float* residual_20 = scratch + 22528;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_20[i] = shifted_ids_13[i] + decoder_projection_19[i];
    });

    float* normalized_21 = scratch + 23552;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_21[i] = normalize(residual_20 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* cross_query_22 = scratch + 24576;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_21[row * 16 + k] * cross_query_weight[col * 16 + k];
        cross_query_22[i] = sum;
    });

    float* cross_key_23 = scratch + 25600;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += residual_12[row * 16 + k] * cross_key_weight[col * 16 + k];
        cross_key_23[i] = sum;
    });

    float* cross_value_24 = scratch + 26624;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += residual_12[row * 16 + k] * cross_value_weight[col * 16 + k];
        cross_value_24[i] = sum;
    });

    float* full_attention_25 = scratch + 27648;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 64;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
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
    });

    float* cross_projection_26 = scratch + 28672;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_25[row * 16 + k] * cross_projection_weight[col * 16 + k];
        cross_projection_26[i] = sum;
    });

    float* residual_27 = scratch + 29696;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_27[i] = residual_20[i] + cross_projection_26[i];
    });

    float* normalized_28 = scratch + 30720;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_28[i] = normalize(residual_27 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* decoder_up_29 = scratch + 31744;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = decoder_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_28[row * 16 + k] * decoder_up_weight[col * 16 + k];
        decoder_up_29[i] = sum;
    });

    float* gelu_30 = scratch + 33792;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_30[i] = gelu(decoder_up_29[i]);
    });

    float* decoder_down_31 = scratch + 35840;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_30[row * 32 + k] * decoder_down_weight[col * 32 + k];
        decoder_down_31[i] = sum;
    });

    float* residual_32 = scratch + 36864;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_32[i] = residual_27[i] + decoder_down_31[i];
    });

    float* normalized_33 = scratch + 37888;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_33[i] = normalize(residual_32 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* logits_34 = output.fp32();
    parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = logits_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_33[row * 16 + k] * logits_weight[col * 16 + k];
        logits_34[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
