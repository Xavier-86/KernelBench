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
    const auto* vision_up_weight = inputs[11].fp32();
    const auto* vision_up_bias = inputs[12].fp32();
    const auto* vision_down_weight = inputs[13].fp32();
    const auto* vision_down_bias = inputs[14].fp32();
    const auto* classifier_weight = inputs[15].fp32();
    const auto* classifier_bias = inputs[16].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 8224 * sizeof(float), stream) != cudaSuccess) return;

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

    float* normalized_2 = scratch + 1024;
    parallel_for(512, stream, [=] __device__ (int i) {
        normalized_2[i] = normalize(tokens_1 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* vision_query_3 = scratch + 1536;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_query_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_2[row * 16 + k] * vision_query_weight[col * 16 + k];
        vision_query_3[i] = sum;
    });

    float* vision_key_4 = scratch + 2048;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_key_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_2[row * 16 + k] * vision_key_weight[col * 16 + k];
        vision_key_4[i] = sum;
    });

    float* vision_value_5 = scratch + 2560;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_value_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_2[row * 16 + k] * vision_value_weight[col * 16 + k];
        vision_value_5[i] = sum;
    });

    float* full_attention_6 = scratch + 3072;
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

    float* vision_projection_7 = scratch + 3584;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_projection_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += full_attention_6[row * 16 + k] * vision_projection_weight[col * 16 + k];
        vision_projection_7[i] = sum;
    });

    float* residual_8 = scratch + 4096;
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_8[i] = tokens_1[i] + vision_projection_7[i];
    });

    float* normalized_9 = scratch + 4608;
    parallel_for(512, stream, [=] __device__ (int i) {
        normalized_9[i] = normalize(residual_8 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* vision_up_10 = scratch + 5120;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = vision_up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_9[row * 16 + k] * vision_up_weight[col * 16 + k];
        vision_up_10[i] = sum;
    });

    float* gelu_11 = scratch + 6144;
    parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_11[i] = gelu(vision_up_10[i]);
    });

    float* vision_down_12 = scratch + 7168;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = vision_down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_11[row * 32 + k] * vision_down_weight[col * 32 + k];
        vision_down_12[i] = sum;
    });

    float* residual_13 = scratch + 7680;
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_13[i] = residual_8[i] + vision_down_12[i];
    });

    float* mean_14 = scratch + 8192;
    parallel_for(32, stream, [=] __device__ (int i) {
        mean_14[i] = reduce(residual_13 + i / 16 * 256 + i % 16, 16, 16, Reduce::Mean);
    });

    float* classifier_15 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += mean_14[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_15[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
