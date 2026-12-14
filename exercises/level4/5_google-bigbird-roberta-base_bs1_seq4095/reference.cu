#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* token_ids = static_cast<const int64_t*>(inputs[0].data);
    const auto* token_embedding = inputs[1].fp32();
    const auto* position_embedding = inputs[2].fp32();
    const auto* layer_query_weight = inputs[3].fp32();
    const auto* layer_query_bias = inputs[4].fp32();
    const auto* layer_key_weight = inputs[5].fp32();
    const auto* layer_key_bias = inputs[6].fp32();
    const auto* layer_value_weight = inputs[7].fp32();
    const auto* layer_value_bias = inputs[8].fp32();
    const auto* layer_projection_weight = inputs[9].fp32();
    const auto* layer_projection_bias = inputs[10].fp32();
    const auto* layer_up_weight = inputs[11].fp32();
    const auto* layer_up_bias = inputs[12].fp32();
    const auto* layer_down_weight = inputs[13].fp32();
    const auto* layer_down_bias = inputs[14].fp32();
    const auto* logits_weight = inputs[15].fp32();
    const auto* logits_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 16384 * sizeof(float), stream) != cudaSuccess) return;

    float* embedded_0 = scratch + 0;
    parallel_for(1024, stream, [=] __device__ (int i) {
        embedded_0[i] = token_embedding[token_ids[i / 16] * 16 + i % 16] + position_embedding[i % 1024];
    });

    float* normalized_1 = scratch + 1024;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_1[i] = normalize(embedded_0 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* layer_query_2 = scratch + 2048;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * layer_query_weight[col * 16 + k];
        layer_query_2[i] = sum;
    });

    float* layer_key_3 = scratch + 3072;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * layer_key_weight[col * 16 + k];
        layer_key_3[i] = sum;
    });

    float* layer_value_4 = scratch + 4096;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_1[row * 16 + k] * layer_value_weight[col * 16 + k];
        layer_value_4[i] = sum;
    });

    float* sparse_attention_5 = scratch + 5120;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 64;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
        for (int j = 0; j < 64; ++j) {
            int key = query + (j - position) * 16;
            if (!(abs(j - position) <= 2 || j == 0 || position == 0 || j == (position * 7 + 3) % 64)) continue;
            float score = 0;
            for (int k = 0; k < 8; ++k) score += layer_query_2[query + k] * layer_key_3[key + k];
            score *= rsqrtf(8.f);
            float next = fmaxf(peak, score);
            float factor = expf(peak - next);
            float weight = expf(score - next);
            sum = sum * factor + weight * layer_value_4[key + feature];
            total = total * factor + weight;
            peak = next;
        }
        sparse_attention_5[i] = sum / total;
    });

    float* layer_projection_6 = scratch + 6144;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += sparse_attention_5[row * 16 + k] * layer_projection_weight[col * 16 + k];
        layer_projection_6[i] = sum;
    });

    float* residual_7 = scratch + 7168;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_7[i] = embedded_0[i] + layer_projection_6[i];
    });

    float* normalized_8 = scratch + 8192;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_8[i] = normalize(residual_7 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* layer_up_9 = scratch + 9216;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = layer_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_8[row * 16 + k] * layer_up_weight[col * 16 + k];
        layer_up_9[i] = sum;
    });

    float* gelu_10 = scratch + 11264;
    parallel_for(2048, stream, [=] __device__ (int i) {
        gelu_10[i] = gelu(layer_up_9[i]);
    });

    float* layer_down_11 = scratch + 13312;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = layer_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_10[row * 32 + k] * layer_down_weight[col * 32 + k];
        layer_down_11[i] = sum;
    });

    float* residual_12 = scratch + 14336;
    parallel_for(1024, stream, [=] __device__ (int i) {
        residual_12[i] = residual_7[i] + layer_down_11[i];
    });

    float* normalized_13 = scratch + 15360;
    parallel_for(1024, stream, [=] __device__ (int i) {
        normalized_13[i] = normalize(residual_12 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* logits_14 = output.fp32();
    parallel_for(4096, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = logits_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_13[row * 16 + k] * logits_weight[col * 16 + k];
        logits_14[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
