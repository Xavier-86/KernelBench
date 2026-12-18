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

__global__ void batch_norm_kernel(
    const float* batch_norm_weight,
    const float* batch_norm_bias,
    const float* batch_norm_running_mean,
    const float* batch_norm_running_var,
    const float* linear_out,
    float* batch_norm_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    batch_norm_weight += instance * 1024;
    batch_norm_bias += instance * 1024;
    batch_norm_running_mean += instance * 1024;
    batch_norm_running_var += instance * 1024;
    linear_out += instance * 2048;
    batch_norm_out += instance * 2048;

    int c = i / 1 % 1024;
    batch_norm_out[i] = (linear_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
}

__global__ void gelu_kernel(const float* batch_norm_out, float* gelu_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    batch_norm_out += instance * 2048;
    gelu_out += instance * 2048;

    gelu_out[i] = gelu(batch_norm_out[i]);
}

__global__ void output_kernel(const float* gelu_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    gelu_out += instance * 2048;
    out += instance * 2048;

    out[i] = fmaxf(0.f, gelu_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024 ||
        inputs[6].count != 1024 ||
        inputs[7].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* gemm_weight = inputs[1].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[2].fp32();  // [1024]
    const float* batch_norm_weight = inputs[3].fp32();  // [1024]
    const float* batch_norm_bias = inputs[4].fp32();  // [1024]
    const float* batch_norm_running_mean = inputs[5].fp32();  // [1024]
    const float* batch_norm_running_var = inputs[6].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6144 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // Normalize features or channels
    float* batch_norm_out = scratch + 2048LL * instances;
    batch_norm_kernel<<<8 * instances, 256, 0, stream>>>(
        batch_norm_weight, batch_norm_bias, batch_norm_running_mean, batch_norm_running_var, linear_out, batch_norm_out);

    // gelu
    float* gelu_out = scratch + 4096LL * instances;
    gelu_kernel<<<8 * instances, 256, 0, stream>>>(batch_norm_out, gelu_out);

    // relu
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(gelu_out, out);
    cudaFreeAsync(scratch, stream);
}
