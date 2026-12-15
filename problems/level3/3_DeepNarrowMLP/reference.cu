#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto features = batch_view<const float>(inputs[0]);
    auto layer0_weight = batch_view<const float>(inputs[1]);
    auto layer0_bias = batch_view<const float>(inputs[2]);
    auto layer1_weight = batch_view<const float>(inputs[3]);
    auto layer1_bias = batch_view<const float>(inputs[4]);
    auto layer2_weight = batch_view<const float>(inputs[5]);
    auto layer2_bias = batch_view<const float>(inputs[6]);
    auto layer3_weight = batch_view<const float>(inputs[7]);
    auto layer3_bias = batch_view<const float>(inputs[8]);
    auto layer4_weight = batch_view<const float>(inputs[9]);
    auto layer4_bias = batch_view<const float>(inputs[10]);
    auto layer5_weight = batch_view<const float>(inputs[11]);
    auto layer5_bias = batch_view<const float>(inputs[12]);
    auto classifier_weight = batch_view<const float>(inputs[13]);
    auto classifier_bias = batch_view<const float>(inputs[14]);

    BatchScratch scratch(384, batch, stream);
    if (!scratch.data) return;

    auto layer0_0 = scratch.view(0);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer0_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += features[row * 32 + k] * layer0_weight[col * 32 + k];
        layer0_0[i] = sum;
    });

    auto relu_1 = scratch.view(32);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(layer0_0[i], 0.f);
    });

    auto layer1_2 = scratch.view(64);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer1_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_1[row * 8 + k] * layer1_weight[col * 8 + k];
        layer1_2[i] = sum;
    });

    auto relu_3 = scratch.view(96);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(layer1_2[i], 0.f);
    });

    auto layer2_4 = scratch.view(128);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer2_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_3[row * 8 + k] * layer2_weight[col * 8 + k];
        layer2_4[i] = sum;
    });

    auto relu_5 = scratch.view(160);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(layer2_4[i], 0.f);
    });

    auto layer3_6 = scratch.view(192);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer3_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_5[row * 8 + k] * layer3_weight[col * 8 + k];
        layer3_6[i] = sum;
    });

    auto relu_7 = scratch.view(224);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_7[i] = fmaxf(layer3_6[i], 0.f);
    });

    auto layer4_8 = scratch.view(256);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer4_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_7[row * 8 + k] * layer4_weight[col * 8 + k];
        layer4_8[i] = sum;
    });

    auto relu_9 = scratch.view(288);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(layer4_8[i], 0.f);
    });

    auto layer5_10 = scratch.view(320);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = layer5_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_9[row * 8 + k] * layer5_weight[col * 8 + k];
        layer5_10[i] = sum;
    });

    auto relu_11 = scratch.view(352);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        relu_11[i] = fmaxf(layer5_10[i], 0.f);
    });

    auto classifier_12 = batch_view<float>(output);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = classifier_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += relu_11[row * 8 + k] * classifier_weight[col * 8 + k];
        classifier_12[i] = sum;
    });
}
