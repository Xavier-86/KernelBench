#include "primitives.cuh"

// Exercise 1/31: 31_ELU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]

    // elu
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = 1.0f * (x[i] > 0 ? x[i] : 1.0f * expm1f(x[i]));
    });
}
