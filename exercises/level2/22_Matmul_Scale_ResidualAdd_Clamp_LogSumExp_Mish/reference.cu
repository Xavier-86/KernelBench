#include "primitives.cuh"

// Exercise 2/22: 22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* matmul_weight = static_cast<const float*>(inputs[1].data);  // [128, 128]
    const auto* matmul_bias = static_cast<const float*>(inputs[2].data);  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 1028 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(256, stream, [=] __device__ (int i) {
        int row = i / 128 % 2, col = i % 128;
        int batch = i / 256;
        float sum = matmul_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * matmul_weight[batch * 16384 + j * 1 + col * 128];
        linear_out[i] = sum;
    });

    // mul
    auto* mul_out = scratch + 256;
    parallel_for(256, stream, [=] __device__ (int i) {
        mul_out[i] = linear_out[i] * 2.0f;
    });

    // add
    auto* add_out = scratch + 512;
    parallel_for(256, stream, [=] __device__ (int i) {
        add_out[i] = mul_out[i] + mul_out[i];
    });

    // clamp
    auto* clamp_out = scratch + 768;
    parallel_for(256, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(10.0f, fmaxf(-10.0f, add_out[i]));
    });

    // logsumexp
    auto* logsumexp_out = scratch + 1024;
    parallel_for(2, stream, [=] __device__ (int i) {
        logsumexp_out[i] = reduce(clamp_out + i / 1 * 128 + i % 1, 128, 1, Reduce::LogSumExp);
    });

    // mish
    auto* mish_out = scratch + 1026;
    parallel_for(2, stream, [=] __device__ (int i) {
        mish_out[i] = logsumexp_out[i] * tanhf(softplus(logsumexp_out[i]));
    });

    // mul
    auto* out = static_cast<float*>(output.data);
    parallel_for(2, stream, [=] __device__ (int i) {
        out[i] = logsumexp_out[i] * mish_out[i];
    });
    cudaFreeAsync(scratch, stream);
}
