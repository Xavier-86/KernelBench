#include "problem.cuh"

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void linear_kernel(
    const float* x,
    const float* gemm_weight,
    const float* gemm_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    gemm_weight += instance * 16384;
    gemm_bias += instance * 128;
    linear_out += instance * 256;

    int row = i / 128 % 2, col = i % 128;
    int batch = i / 256;
    float sum = gemm_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * gemm_weight[batch * 16384 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void sigmoid_kernel(const float* linear_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    linear_out += instance * 256;
    sigmoid_out += instance * 256;

    sigmoid_out[i] = sigmoid(linear_out[i]);
}

__global__ void mul_kernel(const float* sigmoid_out, float* mul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    sigmoid_out += instance * 256;
    mul_out += instance * 256;

    mul_out[i] = sigmoid_out[i] * 2.0f;
}

__global__ void output_kernel(const float* linear_out, const float* mul_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    linear_out += instance * 256;
    mul_out += instance * 256;
    out += instance * 256;

    out[i] = mul_out[i] + linear_out[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* gemm_weight = inputs[1].fp32();  // [128, 128]
    const float* gemm_bias = inputs[2].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 768 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // sigmoid
    float* sigmoid_out = scratch + 256LL * instances;
    sigmoid_kernel<<<instances, 256, 0, stream>>>(linear_out, sigmoid_out);

    // mul
    float* mul_out = scratch + 512LL * instances;
    mul_kernel<<<instances, 256, 0, stream>>>(sigmoid_out, mul_out);

    // add
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(linear_out, mul_out, out);
    cudaFreeAsync(scratch, stream);
}
