#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__device__ double reduce_min(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] < x[best * stride]) best = j;
    }
    return x[best * stride];
}

__device__ float normalize(const float* x, int count, int position, float eps) {
    double mean = reduce_mean(x, count, 1);
    double variance = 0;
    for (int j = 0; j < count; ++j) {
        double diff = x[j] - mean;
        variance += diff * diff;
    }
    return (x[position] - mean) / sqrt(variance / count + eps);
}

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

__global__ void group_norm_kernel(
    const float* group_norm_weight,
    const float* group_norm_bias,
    const float* linear_out,
    float* group_norm_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    group_norm_weight += instance * 1024;
    group_norm_bias += instance * 1024;
    linear_out += instance * 2048;
    group_norm_out += instance * 2048;

    group_norm_out[i] = normalize(linear_out + i / 2 * 2, 2, i % 2, 1e-05f) * group_norm_weight[i / 1 % 1024] + group_norm_bias[i / 1 % 1024];
}

__global__ void min_kernel(const float* group_norm_out, float* min_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    group_norm_out += instance * 2048;
    min_out += instance * 2;

    min_out[i] = reduce_min(group_norm_out + i / 1 * 1024 + i % 1, 1024, 1);
}

__global__ void output_kernel(const float* bias, const float* min_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    bias += instance * 1024;
    min_out += instance * 2;
    out += instance * 2048;

    out[i] = min_out[i / 1 % 2] + bias[i / 2 % 1024];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* bias = inputs[1].fp32();  // [1, 1024, 1, 1]
    const float* gemm_weight = inputs[2].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[3].fp32();  // [1024]
    const float* group_norm_weight = inputs[4].fp32();  // [1024]
    const float* group_norm_bias = inputs[5].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 4098 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // native_group_norm
    float* group_norm_out = scratch + 2048LL * instances;
    group_norm_kernel<<<8 * instances, 256, 0, stream>>>(
        group_norm_weight, group_norm_bias, linear_out, group_norm_out);

    // min
    float* min_out = scratch + 4096LL * instances;
    min_kernel<<<instances, 32, 0, stream>>>(group_norm_out, min_out);

    // add
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(bias, min_out, out);
    cudaFreeAsync(scratch, stream);
}
