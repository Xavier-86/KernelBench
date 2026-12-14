#include "primitives.cuh"

// Exercise 1/41: 41_Max_Pooling_1D (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 1632 ||
        inputs[0].count != 2048) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 64]

    // max_pool2d_with_indices
    auto* out = static_cast<float*>(output.data);
    parallel_for(1632, stream, [=] __device__ (int i) {
        out[i] = pool(i, x, Window{{1, 1, 64}, {1, 1, 51}, {1, 1, 8}, {1, 1, 1}, {0, 0, 4}, {1, 1, 3}}, false);
    });
}
