#include "primitives.cuh"

// Exercise 2/86: 86_Matmul_Divide_GELU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* linear_weight = static_cast<const float*>(inputs[1].data);  // [128, 128]
    const auto* linear_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 512 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 128 % 2, col = i % 128;
        int batch = i / 256;
        float sum = linear_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * linear_weight[batch * 16384 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // div
    auto* div_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        div_out[i] = linear_out[i] / 10.0f;
    });

    // gelu
    auto* out = static_cast<float*>(output.data);
    parallel_for(256, stream, [=] __device__ (int i) {
        out[i] = gelu(div_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
