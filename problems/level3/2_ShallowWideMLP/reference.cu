#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto features = batch_view<const float>(inputs[0]);
    auto layer0_weight = batch_view<const float>(inputs[1]);
    auto layer0_bias = batch_view<const float>(inputs[2]);
    auto layer1_weight = batch_view<const float>(inputs[3]);
    auto layer1_bias = batch_view<const float>(inputs[4]);
    auto classifier_weight = batch_view<const float>(inputs[5]);
    auto classifier_bias = batch_view<const float>(inputs[6]);

    BatchScratch scratch(1024, batch, stream);
    if (!scratch.data) return;

    auto layer0_0 = scratch.view(0);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = layer0_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += features[row * 32 + k] * layer0_weight[col * 32 + k];
        layer0_0[i] = sum;
    });

    auto relu_1 = scratch.view(256);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(layer0_0[i], 0.f);
    });

    auto layer1_2 = scratch.view(512);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 64, col = i % 64;
        float sum = layer1_bias[col];
        for (int k = 0; k < 64; ++k)
            sum += relu_1[row * 64 + k] * layer1_weight[col * 64 + k];
        layer1_2[i] = sum;
    });

    auto relu_3 = scratch.view(768);
    batch.parallel_for(256, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(layer1_2[i], 0.f);
    });

    auto classifier_4 = batch_view<float>(output);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 8, col = i % 8;
        float sum = classifier_bias[col];
        for (int k = 0; k < 64; ++k)
            sum += relu_3[row * 64 + k] * classifier_weight[col * 64 + k];
        classifier_4[i] = sum;
    });
}
