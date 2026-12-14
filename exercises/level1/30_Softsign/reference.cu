#include "primitives.cuh"

// Exercise 1/30: 30_Softsign (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1028 * sizeof(float), stream) != cudaSuccess) return;

    // abs
    auto* abs_out = scratch + 0;
    parallel_for(514, stream, [=] __device__ (int i) {
        abs_out[i] = fabsf(x[i]);
    });

    // add
    auto* add_out = scratch + 514;
    parallel_for(514, stream, [=] __device__ (int i) {
        add_out[i] = abs_out[i] + 1.0f;
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] / add_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
