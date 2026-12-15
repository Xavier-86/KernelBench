#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto vision_query_weight = batch_view<const float>(inputs[3]);
    auto vision_query_bias = batch_view<const float>(inputs[4]);
    auto vision_key_weight = batch_view<const float>(inputs[5]);
    auto vision_key_bias = batch_view<const float>(inputs[6]);
    auto vision_value_weight = batch_view<const float>(inputs[7]);
    auto vision_value_bias = batch_view<const float>(inputs[8]);
    auto vision_projection_weight = batch_view<const float>(inputs[9]);
    auto vision_projection_bias = batch_view<const float>(inputs[10]);

    BatchScratch scratch(3584, batch, stream);
    if (!scratch.data) return;

    auto conv0_0 = scratch.view(0);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 4, 4}, {1, 4, 4},
                      {1, 4, 4}, {0, 0, 0}, {1, 1, 1}};
        conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 16, 1, false);
    });

    auto tokens_1 = scratch.view(512);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        tokens_1[i] = conv0_0[i / 256 * 256 + i % 16 * 16 + i / 16 % 16];
    });

    auto vision_query_2 = scratch.view(1024);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens_1[row * 16 + k] * vision_query_weight[col * 16 + k];
        vision_query_2[i] = sum;
    });

    auto vision_key_3 = scratch.view(1536);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens_1[row * 16 + k] * vision_key_weight[col * 16 + k];
        vision_key_3[i] = sum;
    });

    auto vision_value_4 = scratch.view(2048);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += tokens_1[row * 16 + k] * vision_value_weight[col * 16 + k];
        vision_value_4[i] = sum;
    });

    auto full_attention_5 = scratch.view(2560);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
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

    auto vision_projection_6 = scratch.view(3072);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_5[row * 16 + k] * vision_projection_weight[col * 16 + k];
        vision_projection_6[i] = sum;
    });

    auto residual_7 = batch_view<float>(output);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_7[i] = tokens_1[i] + vision_projection_6[i];
    });
}
