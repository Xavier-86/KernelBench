#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto tokens = batch_view<const float>(inputs[0]);
    auto gpt_query_weight = batch_view<const float>(inputs[1]);
    auto gpt_query_bias = batch_view<const float>(inputs[2]);
    auto gpt_key_weight = batch_view<const float>(inputs[3]);
    auto gpt_key_bias = batch_view<const float>(inputs[4]);
    auto gpt_value_weight = batch_view<const float>(inputs[5]);
    auto gpt_value_bias = batch_view<const float>(inputs[6]);
    auto gpt_projection_weight = batch_view<const float>(inputs[7]);
    auto gpt_projection_bias = batch_view<const float>(inputs[8]);
    auto gpt_up_weight = batch_view<const float>(inputs[9]);
    auto gpt_up_bias = batch_view<const float>(inputs[10]);
    auto gpt_down_weight = batch_view<const float>(inputs[11]);
    auto gpt_down_bias = batch_view<const float>(inputs[12]);

    BatchScratch scratch(6656, batch, stream);
    if (!scratch.data) return;

    auto normalized_0 = scratch.view(0);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_0[i] = normalize(tokens + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto gpt_query_1 = scratch.view(512);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_0[row * 16 + k] * gpt_query_weight[col * 16 + k];
        gpt_query_1[i] = sum;
    });

    auto gpt_key_2 = scratch.view(1024);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_0[row * 16 + k] * gpt_key_weight[col * 16 + k];
        gpt_key_2[i] = sum;
    });

    auto gpt_value_3 = scratch.view(1536);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_0[row * 16 + k] * gpt_value_weight[col * 16 + k];
        gpt_value_3[i] = sum;
    });

    auto causal_attention_4 = scratch.view(2048);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 16;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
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
    });

    auto gpt_projection_5 = scratch.view(2560);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_4[row * 16 + k] * gpt_projection_weight[col * 16 + k];
        gpt_projection_5[i] = sum;
    });

    auto residual_6 = scratch.view(3072);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_6[i] = tokens[i] + gpt_projection_5[i];
    });

    auto normalized_7 = scratch.view(3584);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_7[i] = normalize(residual_6 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto gpt_up_8 = scratch.view(4096);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = gpt_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_7[row * 16 + k] * gpt_up_weight[col * 16 + k];
        gpt_up_8[i] = sum;
    });

    auto gelu_9 = scratch.view(5120);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_9[i] = gelu(gpt_up_8[i]);
    });

    auto gpt_down_10 = scratch.view(6144);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_9[row * 32 + k] * gpt_down_weight[col * 32 + k];
        gpt_down_10[i] = sum;
    });

    auto residual_11 = batch_view<float>(output);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_11[i] = residual_6[i] + gpt_down_10[i];
    });
}
