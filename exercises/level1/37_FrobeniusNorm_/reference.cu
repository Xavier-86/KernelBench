#include "primitives.cuh"

// Exercise 1/37: 37_FrobeniusNorm_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 16, 32, 33]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1 * sizeof(float), stream) != cudaSuccess) return;

    // linalg_vector_norm
    auto* linalg_vector_norm_out = scratch + 0;
    parallel_for(1, stream, [=] __device__ (int i) {
        linalg_vector_norm_out[i] = reduce(x + i / 1 * 33792 + i % 1, 33792, 1, Reduce::Norm);
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(33792, stream, [=] __device__ (int i) {
        out[i] = x[i] / linalg_vector_norm_out[0];
    });
    cudaFreeAsync(scratch, stream);
}
