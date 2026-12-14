#include "primitives.cuh"

// Exercise 1/28: 28_HardSigmoid (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]

    // hardsigmoid
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = fminf(1.f, fmaxf(0.f, (x[i] + 3.f) / 6.f));
    });
}
