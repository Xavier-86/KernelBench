#include "primitives.cuh"

// Exercise 1/95: 95_CrossEntropyLoss (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 2) return;
    const auto* predictions = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* targets = static_cast<const int64_t*>(inputs[1].data);  // [2]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 256 * sizeof(float), stream) != cudaSuccess) return;

    // _log_softmax
    auto* log_softmax_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        log_softmax_out[i] = predictions[i] - reduce(predictions + i - (i / 1 % 128) * 1, 128, 1, Reduce::LogSumExp);
    });

    // nll_loss_forward
    auto* out = static_cast<float*>(output.data);
    parallel_for(1, stream, [=] __device__ (int i) {
        out[i] = -0.5f * (log_softmax_out[targets[0]] + log_softmax_out[128 + targets[1]]);
    });
    cudaFreeAsync(scratch, stream);
}
