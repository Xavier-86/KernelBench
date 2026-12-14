#include "primitives.cuh"

// Exercise 1/96: 96_HuberLoss (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const auto* predictions = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* targets = static_cast<const float*>(inputs[1].data);  // [2, 128]

    // smooth_l1_loss
    auto* out = static_cast<float*>(output.data);
    parallel_for(1, stream, [=] __device__ (int i) {
        float sum = 0;
        for (int j = 0; j < 256; ++j) {
            float d = fabsf(predictions[j] - targets[j]);
            sum += d < 1.f ? 0.5f * d * d : d - 0.5f;
        }
        out[i] = sum / 256;
    });
}
