#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto image = batch_view<const float>(inputs[0]);
    auto conv0_weight = batch_view<const float>(inputs[1]);
    auto conv0_bias = batch_view<const float>(inputs[2]);
    auto conv2_weight = batch_view<const float>(inputs[3]);
    auto conv2_bias = batch_view<const float>(inputs[4]);
    auto conv4_weight = batch_view<const float>(inputs[5]);
    auto conv4_bias = batch_view<const float>(inputs[6]);
    auto shrink7_weight = batch_view<const float>(inputs[7]);
    auto shrink7_bias = batch_view<const float>(inputs[8]);
    auto expand9_weight = batch_view<const float>(inputs[9]);
    auto expand9_bias = batch_view<const float>(inputs[10]);
    auto conv11_weight = batch_view<const float>(inputs[11]);
    auto conv11_bias = batch_view<const float>(inputs[12]);

    BatchScratch scratch(53328, batch, stream);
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
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv2_2[i] = convolution(i, relu_1, conv2_weight, conv2_bias, window, 8, 16, 1, false);
    });

    auto silu_3 = scratch.view(16384);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        silu_3[i] = conv2_2[i] * sigmoid(conv2_2[i]);
    });

    auto conv4_4 = scratch.view(24576);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 3, 3},
                      {1, 1, 1}, {0, 1, 1}, {1, 1, 1}};
        conv4_4[i] = convolution(i, silu_3, conv4_weight, conv4_bias, window, 16, 16, 16, false);
    });

    auto silu_5 = scratch.view(32768);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        silu_5[i] = conv4_4[i] * sigmoid(conv4_4[i]);
    });

    auto pooled_6 = scratch.view(40960);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 1, 1}, {1, 16, 16},
                      {1, 16, 16}, {0, 0, 0}, {1, 1, 1}};
        pooled_6[i] = pool(i, silu_5, window, true);
    });

    auto shrink7_7 = scratch.view(40992);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = shrink7_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += pooled_6[row * 16 + k] * shrink7_weight[col * 16 + k];
        shrink7_7[i] = sum;
    });

    auto silu_8 = scratch.view(41000);
    batch.parallel_for(8, stream, [=] __device__ (int i) {
        silu_8[i] = shrink7_7[i] * sigmoid(shrink7_7[i]);
    });

    auto expand9_9 = scratch.view(41008);
    batch.parallel_for(32, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = expand9_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += silu_8[row * 4 + k] * expand9_weight[col * 4 + k];
        expand9_9[i] = sum;
    });

    auto gated_10 = scratch.view(41040);
    batch.parallel_for(8192, stream, [=] __device__ (int i) {
        gated_10[i] = silu_5[i] * sigmoid(expand9_9[i / 256]);
    });

    auto conv11_11 = scratch.view(49232);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        Window window{{1, 16, 16}, {1, 16, 16}, {1, 1, 1},
                      {1, 1, 1}, {0, 0, 0}, {1, 1, 1}};
        conv11_11[i] = convolution(i, gated_10, conv11_weight, conv11_bias, window, 16, 8, 1, false);
    });

    auto residual_12 = batch_view<float>(output);
    batch.parallel_for(4096, stream, [=] __device__ (int i) {
        residual_12[i] = relu_1[i] + conv11_11[i];
    });
}
