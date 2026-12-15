#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto conv3_weight = batch_view<const float>(inputs[3]);
    auto conv3_bias = batch_view<const float>(inputs[4]);
    auto conv6_weight = batch_view<const float>(inputs[5]);
    auto conv6_bias = batch_view<const float>(inputs[6]);
    auto conv9_weight = batch_view<const float>(inputs[7]);
    auto conv9_bias = batch_view<const float>(inputs[8]);

    BatchScratch scratch(47104, batch, stream);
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

    auto relu_2 = scratch.view(8192);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_2[i] = fmaxf(relu_1[i], 0.f);
    });

    auto conv3_3 = scratch.view(12288);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv3_3[i] = convolution(i, relu_2, conv3_weight, conv3_bias, window, 8, 4, 1, false);
    });

    auto concat_4 = scratch.view(14336);
    batch.parallel_for(6144, stream, [=] __device__ (int i) {
        int batch = i / 3072, offset = i % 3072;
        concat_4[i] = offset < 2048 ? relu_1[batch * 2048 + offset] : conv3_3[batch * 1024 + offset - 2048];
    });

    auto relu_5 = scratch.view(20480);
    batch.parallel_for(6144, stream, [=] __device__ (int i) {
        relu_5[i] = fmaxf(concat_4[i], 0.f);
    });

    auto conv6_6 = scratch.view(26624);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv6_6[i] = convolution(i, relu_5, conv6_weight, conv6_bias, window, 12, 4, 1, false);
    });

    auto concat_7 = scratch.view(28672);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        int batch = i / 4096, offset = i % 4096;
        concat_7[i] = offset < 3072 ? concat_4[batch * 3072 + offset] : conv6_6[batch * 1024 + offset - 3072];
    });

    auto relu_8 = scratch.view(36864);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        relu_8[i] = fmaxf(concat_7[i], 0.f);
    });

    auto conv9_9 = scratch.view(45056);
    batch.parallel_for(2048, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv9_9[i] = convolution(i, relu_8, conv9_weight, conv9_bias, window, 16, 4, 1, false);
    });

    auto concat_10 = batch_view<float>(output);
    batch.parallel_for(10240, stream, [=] __device__ (int i) {
        int batch = i / 5120, offset = i % 5120;
        concat_10[i] = offset < 4096 ? concat_7[batch * 4096 + offset] : conv9_9[batch * 1024 + offset - 4096];
    });
}
