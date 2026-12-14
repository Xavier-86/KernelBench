#include "primitives.cuh"

// Exercise 1/34: 34_InstanceNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 32, 33]

    // native_batch_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(33792, stream, [=] __device__ (int i) {
        out[i] = normalize(x + i / 1056 * 1056, 1056, i % 1056, 1e-05f);
    });
}
