#include "primitives.cuh"

// Exercise 2/68: 68_Matmul_Min_Subtract (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* constant = static_cast<const float*>(inputs[1].data);  // []
    const auto* linear_weight = static_cast<const float*>(inputs[2].data);  // [1024, 128]
    const auto* linear_bias = static_cast<const float*>(inputs[3].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 4096 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = linear_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * linear_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // minimum
    auto* minimum_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        minimum_out[i] = fminf(linear_out[i], constant[0]);
    });

    // sub
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = minimum_out[i] - constant[0];
    });
    cudaFreeAsync(scratch, stream);
}
