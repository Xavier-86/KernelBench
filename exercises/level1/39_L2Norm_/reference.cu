#include "primitives.cuh"

// Exercise 1/39: 39_L2Norm_ (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 2 * sizeof(float), stream) != cudaSuccess) return;

    // linalg_vector_norm
    auto* linalg_vector_norm_out = scratch + 0;
    parallel_for(2, stream, [=] __device__ (int i) {
        linalg_vector_norm_out[i] = reduce(x + i / 1 * 257 + i % 1, 257, 1, Reduce::Norm);
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] / linalg_vector_norm_out[i / 257 % 2];
    });
    cudaFreeAsync(scratch, stream);
}
