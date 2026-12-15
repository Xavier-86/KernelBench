#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto tokens = batch_view<const float>(inputs[0]);
    auto self_query_weight = batch_view<const float>(inputs[1]);
    auto self_query_bias = batch_view<const float>(inputs[2]);
    auto self_key_weight = batch_view<const float>(inputs[3]);
    auto self_key_bias = batch_view<const float>(inputs[4]);
    auto self_value_weight = batch_view<const float>(inputs[5]);
    auto self_value_bias = batch_view<const float>(inputs[6]);
    auto self_projection_weight = batch_view<const float>(inputs[7]);
    auto self_projection_bias = batch_view<const float>(inputs[8]);

    BatchScratch scratch(2048, batch, stream);
    if (!scratch.data) return;

    auto self_query_0 = scratch.view(0);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens[row * 16 + k] * self_query_weight[col * 16 + k];
        self_query_0[i] = sum;
    });

    auto self_key_1 = scratch.view(512);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens[row * 16 + k] * self_key_weight[col * 16 + k];
        self_key_1[i] = sum;
    });

    auto self_value_2 = scratch.view(1024);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens[row * 16 + k] * self_value_weight[col * 16 + k];
        self_value_2[i] = sum;
    });

    auto causal_attention_3 = scratch.view(1536);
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
    });

    auto self_projection_4 = batch_view<float>(output);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_3[row * 16 + k] * self_projection_weight[col * 16 + k];
        self_projection_4[i] = sum;
    });
}
