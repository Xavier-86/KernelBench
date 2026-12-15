#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto token_ids = batch_view<const int64_t>(inputs[0]);
    auto token_embedding = batch_view<const float>(inputs[1]);
    auto position_embedding = batch_view<const float>(inputs[2]);
    auto global_layer_query_weight = batch_view<const float>(inputs[3]);
    auto global_layer_query_bias = batch_view<const float>(inputs[4]);
    auto global_layer_key_weight = batch_view<const float>(inputs[5]);
    auto global_layer_key_bias = batch_view<const float>(inputs[6]);
    auto global_layer_value_weight = batch_view<const float>(inputs[7]);
    auto global_layer_value_bias = batch_view<const float>(inputs[8]);
    auto global_layer_projection_weight = batch_view<const float>(inputs[9]);
    auto global_layer_projection_bias = batch_view<const float>(inputs[10]);
    auto global_layer_up_weight = batch_view<const float>(inputs[11]);
    auto global_layer_up_bias = batch_view<const float>(inputs[12]);
    auto global_layer_down_weight = batch_view<const float>(inputs[13]);
    auto global_layer_down_bias = batch_view<const float>(inputs[14]);
    auto layer_query_weight = batch_view<const float>(inputs[15]);
    auto layer_query_bias = batch_view<const float>(inputs[16]);
    auto layer_key_weight = batch_view<const float>(inputs[17]);
    auto layer_key_bias = batch_view<const float>(inputs[18]);
    auto layer_value_weight = batch_view<const float>(inputs[19]);
    auto layer_value_bias = batch_view<const float>(inputs[20]);
    auto layer_projection_weight = batch_view<const float>(inputs[21]);
    auto layer_projection_bias = batch_view<const float>(inputs[22]);
    auto layer_up_weight = batch_view<const float>(inputs[23]);
    auto layer_up_bias = batch_view<const float>(inputs[24]);
    auto layer_down_weight = batch_view<const float>(inputs[25]);
    auto layer_down_bias = batch_view<const float>(inputs[26]);
    auto logits_weight = batch_view<const float>(inputs[27]);
    auto logits_bias = batch_view<const float>(inputs[28]);

    BatchScratch scratch(30720, batch, stream);
    if (!scratch.data) return;

    auto embedded_0 = scratch.view(0);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        embedded_0[i] = token_embedding[token_ids[i / 16] * 16 + i % 16] + position_embedding[i % 1024];
    });

    auto normalized_1 = scratch.view(1024);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_1[i] = normalize(embedded_0 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto global_layer_query_2 = scratch.view(2048);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * global_layer_query_weight[col * 16 + k];
        global_layer_query_2[i] = sum;
    });

    auto global_layer_key_3 = scratch.view(3072);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * global_layer_key_weight[col * 16 + k];
        global_layer_key_3[i] = sum;
    });

    auto global_layer_value_4 = scratch.view(4096);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * global_layer_value_weight[col * 16 + k];
        global_layer_value_4[i] = sum;
    });

    auto causal_attention_5 = scratch.view(5120);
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

    auto global_layer_projection_6 = scratch.view(6144);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_5[row * 16 + k] * global_layer_projection_weight[col * 16 + k];
        global_layer_projection_6[i] = sum;
    });

    auto residual_7 = scratch.view(7168);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_7[i] = embedded_0[i] + global_layer_projection_6[i];
    });

    auto normalized_8 = scratch.view(8192);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto global_layer_up_9 = scratch.view(9216);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = global_layer_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_8[row * 16 + k] * global_layer_up_weight[col * 16 + k];
        global_layer_up_9[i] = sum;
    });

    auto gelu_10 = scratch.view(11264);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_10[i] = gelu(global_layer_up_9[i]);
    });

    auto global_layer_down_11 = scratch.view(13312);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = global_layer_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_10[row * 32 + k] * global_layer_down_weight[col * 32 + k];
        global_layer_down_11[i] = sum;
    });

    auto residual_12 = scratch.view(14336);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_12[i] = residual_7[i] + global_layer_down_11[i];
    });

    auto normalized_13 = scratch.view(15360);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_13[i] = normalize(residual_12 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto layer_query_14 = scratch.view(16384);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * layer_query_weight[col * 16 + k];
        layer_query_14[i] = sum;
    });

    auto layer_key_15 = scratch.view(17408);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * layer_key_weight[col * 16 + k];
        layer_key_15[i] = sum;
    });

    auto layer_value_16 = scratch.view(18432);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * layer_value_weight[col * 16 + k];
        layer_value_16[i] = sum;
    });

    auto local_attention_17 = scratch.view(19456);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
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

    auto layer_projection_18 = scratch.view(20480);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += local_attention_17[row * 16 + k] * layer_projection_weight[col * 16 + k];
        layer_projection_18[i] = sum;
    });

    auto residual_19 = scratch.view(21504);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_19[i] = residual_12[i] + layer_projection_18[i];
    });

    auto normalized_20 = scratch.view(22528);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_20[i] = normalize(residual_19 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto layer_up_21 = scratch.view(23552);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = layer_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_20[row * 16 + k] * layer_up_weight[col * 16 + k];
        layer_up_21[i] = sum;
    });

    auto gelu_22 = scratch.view(25600);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_22[i] = gelu(layer_up_21[i]);
    });

    auto layer_down_23 = scratch.view(27648);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_22[row * 32 + k] * layer_down_weight[col * 32 + k];
        layer_down_23[i] = sum;
    });

    auto residual_24 = scratch.view(28672);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        residual_24[i] = residual_19[i] + layer_down_23[i];
    });

    auto normalized_25 = scratch.view(29696);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_25[i] = normalize(residual_24 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto logits_26 = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = logits_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_25[row * 16 + k] * logits_weight[col * 16 + k];
        logits_26[i] = sum;
    });
}
