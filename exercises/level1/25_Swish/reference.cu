#include "primitives.cuh"

// Exercise 1/25: 25_Swish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 514 * sizeof(float), stream) != cudaSuccess) return;

    // sigmoid
    auto* sigmoid_out = scratch + 0;
    parallel_for(514, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(x[i]);
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(514, stream, [=] __device__ (int i) {
        out[i] = x[i] * sigmoid_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
