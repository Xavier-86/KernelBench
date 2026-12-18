#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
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

__device__ float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }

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

__global__ void add_kernel(const float* bias, const float* linear_out, float* add_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    bias += instance * 1024;
    linear_out += instance * 2048;
    add_out += instance * 2048;

    add_out[i] = linear_out[i] + bias[i / 1 % 1024];
}

__global__ void hardtanh_kernel(const float* add_out, float* hardtanh_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    add_out += instance * 2048;
    hardtanh_out += instance * 2048;

    hardtanh_out[i] = fminf(1.0f, fmaxf(-1.0f, add_out[i]));
}

__global__ void mish_kernel(const float* hardtanh_out, float* mish_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    hardtanh_out += instance * 2048;
    mish_out += instance * 2048;

    mish_out[i] = hardtanh_out[i] * tanhf(softplus(hardtanh_out[i]));
}

__global__ void output_kernel(
    const float* groupnorm_weight,
    const float* groupnorm_bias,
    const float* mish_out,
    float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    groupnorm_weight += instance * 1024;
    groupnorm_bias += instance * 1024;
    mish_out += instance * 2048;
    out += instance * 2048;

    out[i] = normalize(mish_out + i / 4 * 4, 4, i % 4, 1e-05f) * groupnorm_weight[i / 1 % 1024] + groupnorm_bias[i / 1 % 1024];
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
    const float* bias = inputs[1].fp32();  // [1024]
    const float* gemm_weight = inputs[2].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[3].fp32();  // [1024]
    const float* groupnorm_weight = inputs[4].fp32();  // [1024]
    const float* groupnorm_bias = inputs[5].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 8192 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // add
    float* add_out = scratch + 2048LL * instances;
    add_kernel<<<8 * instances, 256, 0, stream>>>(bias, linear_out, add_out);

    // hardtanh
    float* hardtanh_out = scratch + 4096LL * instances;
    hardtanh_kernel<<<8 * instances, 256, 0, stream>>>(add_out, hardtanh_out);

    // mish
    float* mish_out = scratch + 6144LL * instances;
    mish_kernel<<<8 * instances, 256, 0, stream>>>(hardtanh_out, mish_out);

    // native_group_norm
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(
        groupnorm_weight, groupnorm_bias, mish_out, out);
    cudaFreeAsync(scratch, stream);
}
