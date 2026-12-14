#include "primitives.cuh"

// Exercise 2/37: 37_Matmul_Swish_Sum_GroupNorm (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* bias = static_cast<const float*>(inputs[1].data);  // [1024]
    const auto* matmul_weight = static_cast<const float*>(inputs[2].data);  // [1024, 128]
    const auto* matmul_bias = static_cast<const float*>(inputs[3].data);  // [1024]
    const auto* group_norm_weight = static_cast<const float*>(inputs[4].data);  // [1024]
    const auto* group_norm_bias = static_cast<const float*>(inputs[5].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 8192 * sizeof(float), stream) != cudaSuccess) return;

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

    // sigmoid
    auto* sigmoid_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        sigmoid_out[i] = sigmoid(linear_out[i]);
    });

    // mul
    auto* mul_out = scratch + 4096;
    parallel_for(2048, stream, [=] __device__ (int i) {
        mul_out[i] = sigmoid_out[i] * linear_out[i];
    });

    // add
    auto* add_out = scratch + 6144;
    parallel_for(2048, stream, [=] __device__ (int i) {
        add_out[i] = mul_out[i] + bias[i / 1 % 1024];
    });

    // native_group_norm
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = normalize(add_out + i / 16 * 16, 16, i % 16, 1e-05f) * group_norm_weight[i / 1 % 1024] + group_norm_bias[i / 1 % 1024];
    });
    cudaFreeAsync(scratch, stream);
}
