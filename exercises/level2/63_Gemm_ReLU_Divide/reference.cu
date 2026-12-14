#include "primitives.cuh"

// Exercise 2/63: 63_Gemm_ReLU_Divide (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* linear_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* linear_bias = static_cast<const float*>(inputs[2].data);  // [1024]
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

    // relu
    auto* relu_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        relu_out[i] = fmaxf(0.f, linear_out[i]);
    });

    // div
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = relu_out[i] / 2.0f;
    });
    cudaFreeAsync(scratch, stream);
}
