#include "problem.cuh"

__device__ double reduce_logsumexp(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    double peak = x[best * stride];
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += exp(x[j * stride] - peak);
    return peak + log(sum);
}

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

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

__global__ void sub_kernel(const float* subtract, const float* linear_out, float* sub_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    subtract += instance * 1024;
    linear_out += instance * 2048;
    sub_out += instance * 2048;

    sub_out[i] = linear_out[i] - subtract[i / 1 % 1024];
}

__global__ void mean_kernel(const float* sub_out, float* mean_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    sub_out += instance * 2048;
    mean_out += instance * 2;

    mean_out[i] = reduce_mean(sub_out + i / 1 * 1024 + i % 1, 1024, 1);
}

__global__ void logsumexp_kernel(const float* mean_out, float* logsumexp_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    mean_out += instance * 2;
    logsumexp_out += instance * 2;

    logsumexp_out[i] = reduce_logsumexp(mean_out + i / 1 * 1 + i % 1, 1, 1);
}

__global__ void gelu_kernel(const float* logsumexp_out, float* gelu_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    logsumexp_out += instance * 2;
    gelu_out += instance * 2;

    gelu_out[i] = gelu(logsumexp_out[i]);
}

__global__ void output_kernel(const float* x, const float* gelu_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    gelu_out += instance * 2;
    out += instance * 256;

    out[i] = gelu_out[i / 128 % 2] + x[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* subtract = inputs[1].fp32();  // [1024]
    const float* gemm_weight = inputs[2].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[3].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 4102 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // sub
    float* sub_out = scratch + 2048LL * instances;
    sub_kernel<<<8 * instances, 256, 0, stream>>>(subtract, linear_out, sub_out);

    // mean
    float* mean_out = scratch + 4096LL * instances;
    mean_kernel<<<instances, 32, 0, stream>>>(sub_out, mean_out);

    // logsumexp
    float* logsumexp_out = scratch + 4098LL * instances;
    logsumexp_kernel<<<instances, 32, 0, stream>>>(mean_out, logsumexp_out);

    // gelu
    float* gelu_out = scratch + 4100LL * instances;
    gelu_kernel<<<instances, 32, 0, stream>>>(logsumexp_out, gelu_out);

    // add
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(x, gelu_out, out);
    cudaFreeAsync(scratch, stream);
}
