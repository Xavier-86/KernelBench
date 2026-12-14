#include "primitives.cuh"

// Exercise 2/81: 81_Gemm_Swish_Divide_Clamp_Tanh_Clamp (reduced shape)
void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const auto* x = static_cast<const float*>(inputs[0].data);  // [2, 128]
    const auto* gemm_weight = static_cast<const float*>(inputs[1].data);  // [1024, 128]
    const auto* gemm_bias = static_cast<const float*>(inputs[2].data);  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, 12288 * sizeof(float), stream) != cudaSuccess) return;

    // addmm
    auto* linear_out = scratch + 0;
    parallel_for(2048, stream, [=] __device__ (int i) {
        int row = i / 1024 % 2, col = i % 1024;
        int batch = i / 2048;
        float sum = gemm_bias[col];
        for (int j = 0; j < 128; ++j)
            sum += x[batch * 256 + row * 128 + j * 1]
                 * gemm_weight[batch * 131072 + j * 1 + col * 128];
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
        mul_out[i] = linear_out[i] * sigmoid_out[i];
    });

    // div
    auto* div_out = scratch + 6144;
    parallel_for(2048, stream, [=] __device__ (int i) {
        div_out[i] = mul_out[i] / 2.0f;
    });

    // clamp
    auto* clamp_out = scratch + 8192;
    parallel_for(2048, stream, [=] __device__ (int i) {
        clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, div_out[i]));
    });

    // tanh
    auto* tanh_out = scratch + 10240;
    parallel_for(2048, stream, [=] __device__ (int i) {
        tanh_out[i] = tanhf(clamp_out[i]);
    });

    // clamp
    auto* out = static_cast<float*>(output.data);
    parallel_for(2048, stream, [=] __device__ (int i) {
        out[i] = fminf(1.0f, fmaxf(-1.0f, tanh_out[i]));
    });
    cudaFreeAsync(scratch, stream);
}
