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
    auto conv7_weight = batch_view<const float>(inputs[7]);
    auto conv7_bias = batch_view<const float>(inputs[8]);

    BatchScratch scratch(36864, batch, stream);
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
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 8, 2, false);
    });

    auto relu_3 = scratch.view(12288);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_3[i] = fmaxf(conv2_2[i], 0.f);
    });

    auto shuffled_4 = scratch.view(16384);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        int channel = (i / 256) % 8;
        int source = (channel % 2) * 4 + channel / 2;
        shuffled_4[i] = relu_3[i + (source - channel) * 256];
    });

    auto conv5_5 = scratch.view(20480);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv5_5[i] = convolution(i, shuffled_4, conv5_weight, conv5_bias, window, 8, 8, 8, false);
    });

    auto relu_6 = scratch.view(24576);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_6[i] = fmaxf(conv5_5[i], 0.f);
    });

    auto conv7_7 = scratch.view(28672);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv7_7[i] = convolution(i, relu_6, conv7_weight, conv7_bias, window, 8, 8, 2, false);
    });

    auto residual_8 = scratch.view(32768);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_8[i] = relu_1[i] + conv7_7[i];
    });

    auto relu_9 = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        relu_9[i] = fmaxf(residual_8[i], 0.f);
    });
}
