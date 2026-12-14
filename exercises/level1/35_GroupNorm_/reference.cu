#include "primitives.cuh"

// Exercise 1/35: 35_GroupNorm_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 33792 ||
        inputs[0].count != 33792 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 32, 33]
    const auto* gn_weight = static_cast<const float*>(inputs[1].data);  // [16]
    const auto* gn_bias = static_cast<const float*>(inputs[2].data);  // [16]

    // native_group_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(33792, stream, [=] __device__ (int i) {
        out[i] = normalize(x + i / 2112 * 2112, 2112, i % 2112, 1e-05f) * gn_weight[i / 1056 % 16] + gn_bias[i / 1056 % 16];
    });
}
