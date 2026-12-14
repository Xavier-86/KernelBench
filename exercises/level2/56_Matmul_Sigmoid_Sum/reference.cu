#include "primitives.cuh"

// Exercise 2/56: 56_Matmul_Sigmoid_Sum (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2 ||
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

    // sigmoid
    auto* sigmoid_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(linear_out[i]);
    });

    // sum
    auto* out = static_cast<float*>(output.data);
    parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = reduce(sigmoid_out + i / 1 * 128 + i % 1, 128, 1, Reduce::Sum);
    });
    cudaFreeAsync(scratch, stream);
}
