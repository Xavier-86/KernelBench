#include "primitives.cuh"

// Exercise 1/24: 24_LogSoftmax (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]

    // _log_softmax
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] - reduce(x + i - (i / 1 % 257) * 1, 257, 1, Reduce::LogSumExp);
    });
}
