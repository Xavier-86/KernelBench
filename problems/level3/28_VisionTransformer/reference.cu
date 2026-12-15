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
    auto vision_up_weight = batch_view<const float>(inputs[11]);
    auto vision_up_bias = batch_view<const float>(inputs[12]);
    auto vision_down_weight = batch_view<const float>(inputs[13]);
    auto vision_down_bias = batch_view<const float>(inputs[14]);
    auto classifier_weight = batch_view<const float>(inputs[15]);
    auto classifier_bias = batch_view<const float>(inputs[16]);

    BatchScratch scratch(8224, batch, stream);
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

    auto normalized_2 = scratch.view(1024);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_2[i] = normalize(tokens_1 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto vision_query_3 = scratch.view(1536);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_2[row * 16 + k] * vision_query_weight[col * 16 + k];
        vision_query_3[i] = sum;
    });

    auto vision_key_4 = scratch.view(2048);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_2[row * 16 + k] * vision_key_weight[col * 16 + k];
        vision_key_4[i] = sum;
    });

    auto vision_value_5 = scratch.view(2560);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_2[row * 16 + k] * vision_value_weight[col * 16 + k];
        vision_value_5[i] = sum;
    });

    auto full_attention_6 = scratch.view(3072);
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
            for (int k = 0; k < 8; ++k) score += vision_query_3[query + k] * vision_key_4[key + k];
            score *= rsqrtf(8.f);
            float next = fmaxf(peak, score);
            float factor = expf(peak - next);
            float weight = expf(score - next);
            sum = sum * factor + weight * vision_value_5[key + feature];
            total = total * factor + weight;
            peak = next;
        }
        full_attention_6[i] = sum / total;
    });

    auto vision_projection_7 = scratch.view(3584);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_6[row * 16 + k] * vision_projection_weight[col * 16 + k];
        vision_projection_7[i] = sum;
    });

    auto residual_8 = scratch.view(4096);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_8[i] = tokens_1[i] + vision_projection_7[i];
    });

    auto normalized_9 = scratch.view(4608);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_9[i] = normalize(residual_8 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto vision_up_10 = scratch.view(5120);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = vision_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_9[row * 16 + k] * vision_up_weight[col * 16 + k];
        vision_up_10[i] = sum;
    });

    auto gelu_11 = scratch.view(6144);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_11[i] = gelu(vision_up_10[i]);
    });

    auto vision_down_12 = scratch.view(7168);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_11[row * 32 + k] * vision_down_weight[col * 32 + k];
        vision_down_12[i] = sum;
    });

    auto residual_13 = scratch.view(7680);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_13[i] = residual_8[i] + vision_down_12[i];
    });

    auto mean_14 = scratch.view(8192);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        mean_14[i] = reduce(residual_13 + i / 16 * 256 + i % 16, 16, 16, Reduce::Mean);
    });

    auto classifier_15 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += mean_14[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_15[i] = sum;
    });
}
