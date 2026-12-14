#include "primitives.cuh"

// Exercise 2/76: 76_Gemm_Add_ReLU (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [1024]
    const auto* gemm_weight = static_cast<const float*>(inputs[2].data);  // [1024, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 4096 * sizeof(float), stream) != cudaSuccess) return;

    // mm
    auto* matmul_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = 0;
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
        matmul_out[i] = sum;
    });

    // add
    auto* add_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = matmul_out[i] + bias[i / 1 % 1024];
    });

    // relu
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fmaxf(0.f, add_out[i]);
    });
    cudaFreeAsync(scratch, stream);
}
