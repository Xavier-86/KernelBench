#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* tokens = inputs[0].fp32();
    const auto* self_query_weight = inputs[1].fp32();
    const auto* self_query_bias = inputs[2].fp32();
    const auto* self_key_weight = inputs[3].fp32();
    const auto* self_key_bias = inputs[4].fp32();
    const auto* self_value_weight = inputs[5].fp32();
    const auto* self_value_bias = inputs[6].fp32();
    const auto* self_projection_weight = inputs[7].fp32();
    const auto* self_projection_bias = inputs[8].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 2048 * sizeof(float), stream) != cudaSuccess) return;

    float* self_query_0 = scratch + 0;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens[row * 16 + k] * self_query_weight[col * 16 + k];
        self_query_0[i] = sum;
    });

    float* self_key_1 = scratch + 512;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens[row * 16 + k] * self_key_weight[col * 16 + k];
        self_key_1[i] = sum;
    });

    float* self_value_2 = scratch + 1024;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens[row * 16 + k] * self_value_weight[col * 16 + k];
        self_value_2[i] = sum;
    });

    float* causal_attention_3 = scratch + 1536;
    parallel_for(512, stream, [=] __device__ (int i) {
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

    float* self_projection_4 = output.fp32();
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = self_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_3[row * 16 + k] * self_projection_weight[col * 16 + k];
        self_projection_4[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
