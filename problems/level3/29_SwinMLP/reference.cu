#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto spatial_weight = batch_view<const float>(inputs[3]);
    auto spatial_bias = batch_view<const float>(inputs[4]);
    auto up_weight = batch_view<const float>(inputs[5]);
    auto up_bias = batch_view<const float>(inputs[6]);
    auto down_weight = batch_view<const float>(inputs[7]);
    auto down_bias = batch_view<const float>(inputs[8]);
    auto classifier_weight = batch_view<const float>(inputs[9]);
    auto classifier_bias = batch_view<const float>(inputs[10]);

    BatchScratch scratch(6688, batch, stream);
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

    auto window_mlp_2 = scratch.view(1024);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        window_mlp_2[i] = tokens_1[i / 64 * 64 + i % 4 * 16 + i / 4 % 16];
    });

    auto spatial_3 = scratch.view(1536);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = spatial_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += window_mlp_2[row * 4 + k] * spatial_weight[col * 4 + k];
        spatial_3[i] = sum;
    });

    auto restored_4 = scratch.view(2048);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        restored_4[i] = spatial_3[i / 64 * 64 + i % 16 * 4 + i / 16 % 4];
    });

    auto residual_5 = scratch.view(2560);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_5[i] = tokens_1[i] + restored_4[i];
    });

    auto normalized_6 = scratch.view(3072);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        normalized_6[i] = normalize(residual_5 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    auto up_7 = scratch.view(3584);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_6[row * 16 + k] * up_weight[col * 16 + k];
        up_7[i] = sum;
    });

    auto gelu_8 = scratch.view(4608);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_8[i] = gelu(up_7[i]);
    });

    auto down_9 = scratch.view(5632);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_8[row * 32 + k] * down_weight[col * 32 + k];
        down_9[i] = sum;
    });

    auto residual_10 = scratch.view(6144);
    batch.parallel_for(512, stream, [=] __device__ (int i) {
        residual_10[i] = residual_5[i] + down_9[i];
    });

    auto mean_11 = scratch.view(6656);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        mean_11[i] = reduce(residual_10 + i / 16 * 256 + i % 16, 16, 16, Reduce::Mean);
    });

    auto classifier_12 = batch_view<float>(output);
    batch.parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += mean_11[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_12[i] = sum;
    });
}
