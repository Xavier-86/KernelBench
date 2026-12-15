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
    auto shifted_query_weight = batch_view<const float>(inputs[15]);
    auto shifted_query_bias = batch_view<const float>(inputs[16]);
    auto shifted_key_weight = batch_view<const float>(inputs[17]);
    auto shifted_key_bias = batch_view<const float>(inputs[18]);
    auto shifted_value_weight = batch_view<const float>(inputs[19]);
    auto shifted_value_bias = batch_view<const float>(inputs[20]);
    auto shifted_projection_weight = batch_view<const float>(inputs[21]);
    auto shifted_projection_bias = batch_view<const float>(inputs[22]);
    auto shifted_up_weight = batch_view<const float>(inputs[23]);
    auto shifted_up_bias = batch_view<const float>(inputs[24]);
    auto shifted_down_weight = batch_view<const float>(inputs[25]);
    auto shifted_down_bias = batch_view<const float>(inputs[26]);
    auto classifier_weight = batch_view<const float>(inputs[27]);
    auto classifier_bias = batch_view<const float>(inputs[28]);

    BatchScratch scratch(15904, batch, stream);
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

    auto window_attention_6 = scratch.view(3072);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 16;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
        for (int j = 0; j < 16; ++j) {
            int key = query + (j - position) * 16;
            if (!(j / 4 == position / 4)) continue;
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
        window_attention_6[i] = sum / total;
    });

    auto vision_projection_7 = scratch.view(3584);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += window_attention_6[row * 16 + k] * vision_projection_weight[col * 16 + k];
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

    auto shift_14 = scratch.view(8192);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        shift_14[i] = residual_13[i / 256 * 256 + (i + 32) % 256];
    });

    auto normalized_15 = scratch.view(8704);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_15[i] = normalize(shift_14 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto shifted_query_16 = scratch.view(9216);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = shifted_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_15[row * 16 + k] * shifted_query_weight[col * 16 + k];
        shifted_query_16[i] = sum;
    });

    auto shifted_key_17 = scratch.view(9728);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = shifted_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_15[row * 16 + k] * shifted_key_weight[col * 16 + k];
        shifted_key_17[i] = sum;
    });

    auto shifted_value_18 = scratch.view(10240);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = shifted_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_15[row * 16 + k] * shifted_value_weight[col * 16 + k];
        shifted_value_18[i] = sum;
    });

    auto window_attention_19 = scratch.view(10752);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int feature = i % 8;
        int query = i - feature;
        int position = i / 16 % 16;
        float sum = 0;
        float peak = -CUDART_INF_F, total = 0;
        for (int j = 0; j < 16; ++j) {
            int key = query + (j - position) * 16;
            if (!(j / 4 == position / 4)) continue;
            float score = 0;
            for (int k = 0; k < 8; ++k) score += shifted_query_16[query + k] * shifted_key_17[key + k];
            score *= rsqrtf(8.f);
            float next = fmaxf(peak, score);
            float factor = expf(peak - next);
            float weight = expf(score - next);
            sum = sum * factor + weight * shifted_value_18[key + feature];
            total = total * factor + weight;
            peak = next;
        }
        window_attention_19[i] = sum / total;
    });

    auto shifted_projection_20 = scratch.view(11264);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = shifted_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += window_attention_19[row * 16 + k] * shifted_projection_weight[col * 16 + k];
        shifted_projection_20[i] = sum;
    });

    auto residual_21 = scratch.view(11776);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_21[i] = shift_14[i] + shifted_projection_20[i];
    });

    auto normalized_22 = scratch.view(12288);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_22[i] = normalize(residual_21 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto shifted_up_23 = scratch.view(12800);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = shifted_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_22[row * 16 + k] * shifted_up_weight[col * 16 + k];
        shifted_up_23[i] = sum;
    });

    auto gelu_24 = scratch.view(13824);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_24[i] = gelu(shifted_up_23[i]);
    });

    auto shifted_down_25 = scratch.view(14848);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = shifted_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_24[row * 32 + k] * shifted_down_weight[col * 32 + k];
        shifted_down_25[i] = sum;
    });

    auto residual_26 = scratch.view(15360);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_26[i] = residual_21[i] + shifted_down_25[i];
    });

    auto mean_27 = scratch.view(15872);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        mean_27[i] = reduce(residual_26 + i / 16 * 256 + i % 16, 16, 16, Reduce::Mean);
    });

    auto classifier_28 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += mean_27[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_28[i] = sum;
    });
}
