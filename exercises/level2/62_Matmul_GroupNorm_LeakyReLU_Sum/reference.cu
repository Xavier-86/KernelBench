#include "primitives.cuh"

// Exercise 2/62: 62_Matmul_GroupNorm_LeakyReLU_Sum (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* fc_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* fc_bias = static_cast<const float*>(inputs[2].data);  // [1024]
    const auto* gn_weight = static_cast<const float*>(inputs[3].data);  // [1024]
    const auto* gn_bias = static_cast<const float*>(inputs[4].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 6144 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = fc_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * fc_weight[batch * 131072 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // native_group_norm
    auto* group_norm_out = scratch + 2048;
    parallel_for(2048, stream, [=] __device__ (int i) {
        group_norm_out[i] = normalize(linear_out + i / 2 * 2, 2, i % 2, 1e-05f) * gn_weight[i / 1 % 1024] + gn_bias[i / 1 % 1024];
    });

    // leaky_relu
    auto* leaky_relu_out = scratch + 4096;
    parallel_for(2048, stream, [=] __device__ (int i) {
        leaky_relu_out[i] = group_norm_out[i] >= 0 ? group_norm_out[i] : 0.01f * group_norm_out[i];
    });

    // add
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = leaky_relu_out[i] + leaky_relu_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
