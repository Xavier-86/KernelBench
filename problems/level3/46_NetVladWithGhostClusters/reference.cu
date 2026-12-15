#include "channel_softmax.cuh"

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    auto descriptors = batch_view<const float>(inputs[0]);
    auto centers = batch_view<const float>(inputs[1]);
    auto assignment_weight = batch_view<const float>(inputs[2]);
    auto assignment_bias = batch_view<const float>(inputs[3]);

    BatchScratch scratch(272, batch, stream);
    if (!scratch.data) return;

    auto assignment_0 = scratch.view(0);
    batch.parallel_for(144, stream, [=] __device__ (int i) {
        int row = i / 6, col = i % 6;
        float sum = assignment_bias[col];
        for (int k = 0; k < 8; ++k)
            sum += descriptors[row * 8 + k] * assignment_weight[col * 8 + k];
        assignment_0[i] = sum;
    });

    channel_softmax(batch, assignment_0, assignment_0, 24, 6, 1, stream);

    auto residuals_1 = scratch.view(144);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        int batch = i / 32, cluster = i / 8 % 4, feature = i % 8;
        float sum = 0;
        for (int j = 0; j < 12; ++j) {
            int row = batch * 12 + j;
            float weight = assignment_0[row * 6 + cluster];
            sum += weight * (descriptors[row * 8 + feature] - centers[cluster * 8 + feature]);
        }
        residuals_1[i] = sum;
    });

    auto intra_2 = scratch.view(208);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        intra_2[i] = residuals_1[i] / reduce(residuals_1 + i / 8 * 8, 8, 1, Reduce::Norm);
    });

    auto descriptor_3 = batch_view<float>(output);
    batch.parallel_for(64, stream, [=] __device__ (int i) {
        descriptor_3[i] = intra_2[i] / reduce(intra_2 + i / 32 * 32, 32, 1, Reduce::Norm);
    });
}
