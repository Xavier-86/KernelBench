#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto token_ids = batch_view<const int64_t>(inputs[0]);
    auto token_embedding = batch_view<const float>(inputs[1]);
    auto position_embedding = batch_view<const float>(inputs[2]);
    auto encoder_query_weight = batch_view<const float>(inputs[3]);
    auto encoder_query_bias = batch_view<const float>(inputs[4]);
    auto encoder_key_weight = batch_view<const float>(inputs[5]);
    auto encoder_key_bias = batch_view<const float>(inputs[6]);
    auto encoder_value_weight = batch_view<const float>(inputs[7]);
    auto encoder_value_bias = batch_view<const float>(inputs[8]);
    auto encoder_projection_weight = batch_view<const float>(inputs[9]);
    auto encoder_projection_bias = batch_view<const float>(inputs[10]);
    auto encoder_up_weight = batch_view<const float>(inputs[11]);
    auto encoder_up_bias = batch_view<const float>(inputs[12]);
    auto encoder_down_weight = batch_view<const float>(inputs[13]);
    auto encoder_down_bias = batch_view<const float>(inputs[14]);
    auto decoder_query_weight = batch_view<const float>(inputs[15]);
    auto decoder_query_bias = batch_view<const float>(inputs[16]);
    auto decoder_key_weight = batch_view<const float>(inputs[17]);
    auto decoder_key_bias = batch_view<const float>(inputs[18]);
    auto decoder_value_weight = batch_view<const float>(inputs[19]);
    auto decoder_value_bias = batch_view<const float>(inputs[20]);
    auto decoder_projection_weight = batch_view<const float>(inputs[21]);
    auto decoder_projection_bias = batch_view<const float>(inputs[22]);
    auto cross_query_weight = batch_view<const float>(inputs[23]);
    auto cross_query_bias = batch_view<const float>(inputs[24]);
    auto cross_key_weight = batch_view<const float>(inputs[25]);
    auto cross_key_bias = batch_view<const float>(inputs[26]);
    auto cross_value_weight = batch_view<const float>(inputs[27]);
    auto cross_value_bias = batch_view<const float>(inputs[28]);
    auto cross_projection_weight = batch_view<const float>(inputs[29]);
    auto cross_projection_bias = batch_view<const float>(inputs[30]);
    auto decoder_up_weight = batch_view<const float>(inputs[31]);
    auto decoder_up_bias = batch_view<const float>(inputs[32]);
    auto decoder_down_weight = batch_view<const float>(inputs[33]);
    auto decoder_down_bias = batch_view<const float>(inputs[34]);
    auto logits_weight = batch_view<const float>(inputs[35]);
    auto logits_bias = batch_view<const float>(inputs[36]);

    BatchScratch scratch(38912, batch, stream);
    if (!scratch.data) return;

    auto embedded_0 = scratch.view(0);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        embedded_0[i] = token_embedding[token_ids[i / 16] * 16 + i % 16] + position_embedding[i % 1024];
    });

    auto normalized_1 = scratch.view(1024);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_1[i] = normalize(embedded_0 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto encoder_query_2 = scratch.view(2048);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * encoder_query_weight[col * 16 + k];
        encoder_query_2[i] = sum;
    });

    auto encoder_key_3 = scratch.view(3072);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * encoder_key_weight[col * 16 + k];
        encoder_key_3[i] = sum;
    });

    auto encoder_value_4 = scratch.view(4096);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * encoder_value_weight[col * 16 + k];
        encoder_value_4[i] = sum;
    });

    auto full_attention_5 = scratch.view(5120);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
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

    auto encoder_projection_6 = scratch.view(6144);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_5[row * 16 + k] * encoder_projection_weight[col * 16 + k];
        encoder_projection_6[i] = sum;
    });

    auto residual_7 = scratch.view(7168);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_7[i] = embedded_0[i] + encoder_projection_6[i];
    });

    auto normalized_8 = scratch.view(8192);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto encoder_up_9 = scratch.view(9216);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = encoder_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_8[row * 16 + k] * encoder_up_weight[col * 16 + k];
        encoder_up_9[i] = sum;
    });

    auto gelu_10 = scratch.view(11264);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_10[i] = gelu(encoder_up_9[i]);
    });

    auto encoder_down_11 = scratch.view(13312);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = encoder_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_10[row * 32 + k] * encoder_down_weight[col * 32 + k];
        encoder_down_11[i] = sum;
    });

    auto residual_12 = scratch.view(14336);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_12[i] = residual_7[i] + encoder_down_11[i];
    });

    auto shifted_ids_13 = scratch.view(15360);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        shifted_ids_13[i] = token_embedding[token_ids[i / 1024 * 64 + (i / 16 + 63) % 64] * 16 + i % 16] + position_embedding[i % 1024];
    });

    auto normalized_14 = scratch.view(16384);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_14[i] = normalize(shifted_ids_13 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto decoder_query_15 = scratch.view(17408);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_14[row * 16 + k] * decoder_query_weight[col * 16 + k];
        decoder_query_15[i] = sum;
    });

    auto decoder_key_16 = scratch.view(18432);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_14[row * 16 + k] * decoder_key_weight[col * 16 + k];
        decoder_key_16[i] = sum;
    });

    auto decoder_value_17 = scratch.view(19456);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_14[row * 16 + k] * decoder_value_weight[col * 16 + k];
        decoder_value_17[i] = sum;
    });

    auto causal_attention_18 = scratch.view(20480);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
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

    auto decoder_projection_19 = scratch.view(21504);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_18[row * 16 + k] * decoder_projection_weight[col * 16 + k];
        decoder_projection_19[i] = sum;
    });

    auto residual_20 = scratch.view(22528);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_20[i] = shifted_ids_13[i] + decoder_projection_19[i];
    });

    auto normalized_21 = scratch.view(23552);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_21[i] = normalize(residual_20 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto cross_query_22 = scratch.view(24576);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_21[row * 16 + k] * cross_query_weight[col * 16 + k];
        cross_query_22[i] = sum;
    });

    auto cross_key_23 = scratch.view(25600);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += residual_12[row * 16 + k] * cross_key_weight[col * 16 + k];
        cross_key_23[i] = sum;
    });

    auto cross_value_24 = scratch.view(26624);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += residual_12[row * 16 + k] * cross_value_weight[col * 16 + k];
        cross_value_24[i] = sum;
    });

    auto full_attention_25 = scratch.view(27648);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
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

    auto cross_projection_26 = scratch.view(28672);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = cross_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_25[row * 16 + k] * cross_projection_weight[col * 16 + k];
        cross_projection_26[i] = sum;
    });

    auto residual_27 = scratch.view(29696);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_27[i] = residual_20[i] + cross_projection_26[i];
    });

    auto normalized_28 = scratch.view(30720);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_28[i] = normalize(residual_27 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto decoder_up_29 = scratch.view(31744);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = decoder_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_28[row * 16 + k] * decoder_up_weight[col * 16 + k];
        decoder_up_29[i] = sum;
    });

    auto gelu_30 = scratch.view(33792);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_30[i] = gelu(decoder_up_29[i]);
    });

    auto decoder_down_31 = scratch.view(35840);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = decoder_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_30[row * 32 + k] * decoder_down_weight[col * 32 + k];
        decoder_down_31[i] = sum;
    });

    auto residual_32 = scratch.view(36864);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_32[i] = residual_27[i] + decoder_down_31[i];
    });

    auto normalized_33 = scratch.view(37888);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_33[i] = normalize(residual_32 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto logits_34 = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = logits_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_33[row * 16 + k] * logits_weight[col * 16 + k];
        logits_34[i] = sum;
    });
}
