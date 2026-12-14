#include "primitives.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const auto* descriptors = inputs[0].fp32();
    const auto* centers = inputs[1].fp32();
    const auto* assignment_weight = inputs[2].fp32();
    const auto* assignment_bias = inputs[3].fp32();

    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 272 * sizeof(float), stream) != cudaSuccess) return;

    float* assignment_0 = scratch + 0;
    parallel_for(144, stream, [=] __device__ (int i) {
        int row = i / 6, col = i % 6;
        float sum = assignment_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += descriptors[row * 8 + k] * assignment_weight[col * 8 + k];
        assignment_0[i] = sum;
    });

    float* residuals_1 = scratch + 144;
    parallel_for(64, stream, [=] __device__ (int i) {
        int batch = i / 32, cluster = i / 8 % 4, feature = i % 8;
        float sum = 0;
        for (int j = 0; j < 12; ++j) {
            int row = batch * 12 + j;
            const float* scores = assignment_0 + row * 6;
            float weight = exp(scores[cluster] - reduce(scores, 6, 1, Reduce::LogSumExp));
            sum += weight * (descriptors[row * 8 + feature] - centers[cluster * 8 + feature]);
        }
        residuals_1[i] = sum;
    });

    float* intra_2 = scratch + 208;
    parallel_for(64, stream, [=] __device__ (int i) {
        intra_2[i] = residuals_1[i] / reduce(residuals_1 + i / 8 * 8, 8, 1, Reduce::Norm);
    });

    float* descriptor_3 = output.fp32();
    parallel_for(64, stream, [=] __device__ (int i) {
        descriptor_3[i] = intra_2[i] / reduce(intra_2 + i / 32 * 32, 32, 1, Reduce::Norm);
    });
    cudaFreeAsync(scratch, stream);
}
