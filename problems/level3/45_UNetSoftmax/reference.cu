#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto conv2_weight = batch_view<const float>(inputs[3]);
    auto conv2_bias = batch_view<const float>(inputs[4]);
    auto conv5_weight = batch_view<const float>(inputs[5]);
    auto conv5_bias = batch_view<const float>(inputs[6]);
    auto conv9_weight = batch_view<const float>(inputs[7]);
    auto conv9_bias = batch_view<const float>(inputs[8]);
    auto conv11_weight = batch_view<const float>(inputs[9]);
    auto conv11_bias = batch_view<const float>(inputs[10]);

    BatchScratch scratch(52224, batch, stream);
    if (!scratch.data) return;

    auto conv0_0 = scratch.view(0);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv0_0[i] = convolution(i, image, conv0_weight, conv0_bias, window, 3, 8, 1, false);
    });

    auto relu_1 = scratch.view(4096);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_1[i] = fmaxf(conv0_0[i], 0.f);
    });

    auto conv2_2 = scratch.view(8192);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 1, false);
    });

    auto relu_3 = scratch.view(12288);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    auto pooled_4 = scratch.view(16384);
    batch.parallel_for(1024, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 8, 8}, {1, 2, 2},
                      {1, 2, 2}, {0, 0, 0}, {1, 1, 1}};
        pooled_4[i] = pool(i, relu_3, window, false);
    });

    auto conv5_5 = scratch.view(17408);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 8, 8}, {1, 8, 8}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, pooled_4, conv5_weight, conv5_bias, window, 8, 16, 1, false);
    });

    auto relu_6 = scratch.view(19456);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    auto upsampled_7 = scratch.view(21504);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        upsampled_7[i] = relu_6[i / 256 * 64 + i / 32 % 8 * 8 + i % 16 / 2];
    });

    auto concat_8 = scratch.view(29696);
    batch.parallel_for(12288, stream, [=] __device__ (int i) {
        int batch = i / 6144, offset = i % 6144;
        concat_8[i] = offset < 2048 ? relu_3[batch * 2048 + offset] : upsampled_7[batch * 4096 + offset - 2048];
    });

    auto conv9_9 = scratch.view(41984);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, concat_8, conv9_weight, conv9_bias, window, 24, 8, 1, false);
    });

    auto relu_10 = scratch.view(46080);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_10[i] = fmaxf(conv9_9[i], 0.f);
    });

    auto conv11_11 = scratch.view(50176);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, relu_10, conv11_weight, conv11_bias, window, 8, 4, 1, false);
    });

    auto probability_12 = batch_view<float>(output);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        probability_12[i] = exp(conv11_11[i] - reduce(conv11_11 + i - i / 256 % 4 * 256, 4, 256, Reduce::LogSumExp));
    });
}
