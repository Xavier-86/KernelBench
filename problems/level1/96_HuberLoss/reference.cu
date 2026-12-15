#include "primitives.cuh"

// Problem 1/96: 96_HuberLoss
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const Batch batch{output.instances};
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    auto predictions = batch_view<const float>(inputs[0]);  // [2, 128]
    auto targets = batch_view<const float>(inputs[1]);  // [2, 128]

    // smooth_l1_loss
    auto out = batch_view<float>(output);
    batch.parallel_for(1, stream, [=] __device__ (int i) {
        float sum = 0;
        for (int j = 0; j < 256; ++j) {
            float d = fabsf(predictions[j] - targets[j]);
            sum += d < 1.f ? 0.5f * d * d : d - 0.5f;
        }
        out[i] = sum / 256;
    });
}
