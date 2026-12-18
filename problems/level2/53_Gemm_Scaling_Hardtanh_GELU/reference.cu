#include "problem.cuh"

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void linear_kernel(
    const float* x,
    const float* gemm_weight,
    const float* gemm_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    gemm_weight += instance * 131072;
    gemm_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = gemm_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * gemm_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void mul_kernel(const float* linear_out, float* mul_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    mul_out += instance * 2048;

    mul_out[i] = linear_out[i] * 0.5f;
}

__global__ void hardtanh_kernel(const float* mul_out, float* hardtanh_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    mul_out += instance * 2048;
    hardtanh_out += instance * 2048;

    hardtanh_out[i] = fminf(2.0f, fmaxf(-2.0f, mul_out[i]));
}

__global__ void output_kernel(const float* hardtanh_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    hardtanh_out += instance * 2048;
    out += instance * 2048;

    out[i] = gelu(hardtanh_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* gemm_weight = inputs[1].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[2].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6144 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // mul
    float* mul_out = scratch + 2048LL * instances;
    mul_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, mul_out);

    // hardtanh
    float* hardtanh_out = scratch + 4096LL * instances;
    hardtanh_kernel<<<8 * instances, 256, 0, stream>>>(mul_out, hardtanh_out);

    // gelu
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(hardtanh_out, out);
    cudaFreeAsync(scratch, stream);
}
