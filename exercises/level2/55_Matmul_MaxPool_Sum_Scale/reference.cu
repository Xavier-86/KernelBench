#include "primitives.cuh"

// Exercise 2/55: 55_Matmul_MaxPool_Sum_Scale (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* matmul_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* matmul_bias = static_cast<const float*>(inputs[2].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 3074 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // max_pool2d_with_indices
    auto* max_pool2d_out = scratch + 2048;
    parallel_for(1024, stream, [=] __device__ (int i) {
        max_pool2d_out[i] = pool(i, linear_out, Window{{1, 1, 1024}, {1, 1, 512}, {1, 1, 2}, {1, 1, 2}, {0, 0, 0}, {1, 1, 1}}, false);
    });

    // sum
    auto* sum_out = scratch + 3072;
    parallel_for(2, stream, [=] __device__ (int i) {
        sum_out[i] = reduce(max_pool2d_out + i / 1 * 512 + i % 1, 512, 1, Reduce::Sum);
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = sum_out[i] * 0.5f;
    });
    cudaFreeAsync(scratch, stream);
}
