#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* image = inputs[0].fp32();
    const auto* conv0_weight = inputs[1].fp32();
    const auto* conv0_bias = inputs[2].fp32();
    const auto* spatial_weight = inputs[3].fp32();
    const auto* spatial_bias = inputs[4].fp32();
    const auto* up_weight = inputs[5].fp32();
    const auto* up_bias = inputs[6].fp32();
    const auto* down_weight = inputs[7].fp32();
    const auto* down_bias = inputs[8].fp32();
    const auto* classifier_weight = inputs[9].fp32();
    const auto* classifier_bias = inputs[10].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 6688 * sizeof(float), stream) != cudaSuccess) return;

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

    float* window_mlp_2 = scratch + 1024;
    parallel_for(512, stream, [=] __device__ (int i) {
        window_mlp_2[i] = tokens_1[i / 64 * 64 + i % 4 * 16 + i / 4 % 16];
    });

    float* spatial_3 = scratch + 1536;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 4, col = i % 4;
        float sum = spatial_bias[col];
        for (int k = 0; k < 4; ++k)
            sum += window_mlp_2[row * 4 + k] * spatial_weight[col * 4 + k];
        spatial_3[i] = sum;
    });

    float* restored_4 = scratch + 2048;
    parallel_for(512, stream, [=] __device__ (int i) {
        restored_4[i] = spatial_3[i / 64 * 64 + i % 16 * 4 + i / 16 % 4];
    });

    float* residual_5 = scratch + 2560;
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_5[i] = tokens_1[i] + restored_4[i];
    });

    float* normalized_6 = scratch + 3072;
    parallel_for(512, stream, [=] __device__ (int i) {
        normalized_6[i] = normalize(residual_5 + (i / 16) * 16, 16, i % 16, 1e-5f);
    });

    float* up_7 = scratch + 3584;
    parallel_for(1024, stream, [=] __device__ (int i) {
        int row = i / 32, col = i % 32;
        float sum = up_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += normalized_6[row * 16 + k] * up_weight[col * 16 + k];
        up_7[i] = sum;
    });

    float* gelu_8 = scratch + 4608;
    parallel_for(1024, stream, [=] __device__ (int i) {
        gelu_8[i] = gelu(up_7[i]);
    });

    float* down_9 = scratch + 5632;
    parallel_for(512, stream, [=] __device__ (int i) {
        int row = i / 16, col = i % 16;
        float sum = down_bias[col];
        for (int k = 0; k < 32; ++k)
            sum += gelu_8[row * 32 + k] * down_weight[col * 32 + k];
        down_9[i] = sum;
    });

    float* residual_10 = scratch + 6144;
    parallel_for(512, stream, [=] __device__ (int i) {
        residual_10[i] = residual_5[i] + down_9[i];
    });

    float* mean_11 = scratch + 6656;
    parallel_for(32, stream, [=] __device__ (int i) {
        mean_11[i] = reduce(residual_10 + i / 16 * 256 + i % 16, 16, 16, Reduce::Mean);
    });

    float* classifier_12 = output.fp32();
    parallel_for(20, stream, [=] __device__ (int i) {
        int row = i / 10, col = i % 10;
        float sum = classifier_bias[col];
        for (int k = 0; k < 16; ++k)
            sum += mean_11[row * 16 + k] * classifier_weight[col * 16 + k];
        classifier_12[i] = sum;
    });
    cudaFreeAsync(scratch, stream);
}
