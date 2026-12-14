#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* tokens = inputs[0].fp32();
    const auto* gpt_query_weight = inputs[1].fp32();
    const auto* gpt_query_bias = inputs[2].fp32();
    const auto* gpt_key_weight = inputs[3].fp32();
    const auto* gpt_key_bias = inputs[4].fp32();
    const auto* gpt_value_weight = inputs[5].fp32();
    const auto* gpt_value_bias = inputs[6].fp32();
    const auto* gpt_projection_weight = inputs[7].fp32();
    const auto* gpt_projection_bias = inputs[8].fp32();
    const auto* gpt_up_weight = inputs[9].fp32();
    const auto* gpt_up_bias = inputs[10].fp32();
    const auto* gpt_down_weight = inputs[11].fp32();
    const auto* gpt_down_bias = inputs[12].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 6656 * sizeof(float), stream) != cudaSuccess) return;

    float* normalized_0 = scratch + 0;
    parallel_for(512, stream, [=] __device__ (int i) {
        normalized_0[i] = normalize(tokens + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* gpt_query_1 = scratch + 512;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_0[row * 16 + k] * gpt_query_weight[col * 16 + k];
        gpt_query_1[i] = sum;
    });

    float* gpt_key_2 = scratch + 1024;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_0[row * 16 + k] * gpt_key_weight[col * 16 + k];
        gpt_key_2[i] = sum;
    });

    float* gpt_value_3 = scratch + 1536;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_0[row * 16 + k] * gpt_value_weight[col * 16 + k];
        gpt_value_3[i] = sum;
    });

    float* causal_attention_4 = scratch + 2048;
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

    float* gpt_projection_5 = scratch + 2560;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += causal_attention_4[row * 16 + k] * gpt_projection_weight[col * 16 + k];
        gpt_projection_5[i] = sum;
    });

    float* residual_6 = scratch + 3072;
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_6[i] = tokens[i] + gpt_projection_5[i];
    });

    float* normalized_7 = scratch + 3584;
    parallel_for(512, stream, [=] __device__ (int i) {
        normalized_7[i] = normalize(residual_6 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* gpt_up_8 = scratch + 4096;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = gpt_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_7[row * 16 + k] * gpt_up_weight[col * 16 + k];
        gpt_up_8[i] = sum;
    });

    float* gelu_9 = scratch + 5120;
    parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_9[i] = gelu(gpt_up_8[i]);
    });

    float* gpt_down_10 = scratch + 6144;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = gpt_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_9[row * 32 + k] * gpt_down_weight[col * 32 + k];
        gpt_down_10[i] = sum;
    });

    float* residual_11 = output.fp32();
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_11[i] = residual_6[i] + gpt_down_10[i];
    });
    cudaFreeAsync(scratch, stream);
}
