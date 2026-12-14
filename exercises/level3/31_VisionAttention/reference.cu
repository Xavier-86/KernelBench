#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* vision_query_weight = inputs[3].fp32();
    const auto* vision_query_bias = inputs[4].fp32();
    const auto* vision_key_weight = inputs[5].fp32();
    const auto* vision_key_bias = inputs[6].fp32();
    const auto* vision_value_weight = inputs[7].fp32();
    const auto* vision_value_bias = inputs[8].fp32();
    const auto* vision_projection_weight = inputs[9].fp32();
    const auto* vision_projection_bias = inputs[10].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 3584 * sizeof(float), stream) != cudaSuccess) return;

    float* conv0_0 = scratch + 0;
    parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 4, 4}, {1, 4, 4},
                      {1, 4, 4}, {0, 0, 0}, {1, 1, 1}};
        conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 16, 1, false);
    });

    float* tokens_1 = scratch + 512;
    parallel_for(512, stream, [=] __device__ (int i) {
        tokens_1[i] = conv0_0[i / 256 * 256 + i % 16 * 16 + i / 16 % 16];
    });

    float* vision_query_2 = scratch + 1024;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens_1[row * 16 + k] * vision_query_weight[col * 16 + k];
        vision_query_2[i] = sum;
    });

    float* vision_key_3 = scratch + 1536;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens_1[row * 16 + k] * vision_key_weight[col * 16 + k];
        vision_key_3[i] = sum;
    });

    float* vision_value_4 = scratch + 2048;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens_1[row * 16 + k] * vision_value_weight[col * 16 + k];
        vision_value_4[i] = sum;
    });

    float* full_attention_5 = scratch + 2560;
    parallel_for(512, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 16;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
        for (int j = 0; j < 16; ++j) {
            int key = query + (j - position) * 16;
            if (!(true)) continue;
            float score = 0;
            for (int k = 0; k < 8; ++k) score += vision_query_2[query + k] * vision_key_3[key + k];
            score *= rsqrtf(8.f);
            float next = fmaxf(peak, score);
            float factor = expf(peak - next);
            float weight = expf(score - next);
            sum = sum * factor + weight * vision_value_4[key + feature];
            total = total * factor + weight;
            peak = next;
        }
        full_attention_5[i] = sum / total;
    });

    float* vision_projection_6 = scratch + 3072;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_5[row * 16 + k] * vision_projection_weight[col * 16 + k];
        vision_projection_6[i] = sum;
    });

    float* residual_7 = output.fp32();
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_7[i] = tokens_1[i] + vision_projection_6[i];
    });
    cudaFreeAsync(scratch, stream);
}
