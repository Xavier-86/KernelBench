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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void linear_kernel(
    const float* x,
    const float* matmul_weight,
    const float* matmul_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    matmul_weight += instance * 131072;
    matmul_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = matmul_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * matmul_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void sigmoid_kernel(const float* linear_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    sigmoid_out += instance * 2048;

    sigmoid_out[i] = sigmoid(linear_out[i]);
}

__global__ void mul_kernel(const float* linear_out, const float* sigmoid_out, float* mul_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    sigmoid_out += instance * 2048;
    mul_out += instance * 2048;

    mul_out[i] = sigmoid_out[i] * linear_out[i];
}

__global__ void add_kernel(const float* bias, const float* mul_out, float* add_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    bias += instance * 1024;
    mul_out += instance * 2048;
    add_out += instance * 2048;

    add_out[i] = mul_out[i] + bias[i / 1 % 1024];
}

__global__ void output_kernel(
    const float* group_norm_weight,
    const float* group_norm_bias,
    const float* add_out,
    float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    group_norm_weight += instance * 1024;
    group_norm_bias += instance * 1024;
    add_out += instance * 2048;
    out += instance * 2048;

    out[i] = normalize(add_out + i / 16 * 16, 16, i % 16, 1e-05f) * group_norm_weight[i / 1 % 1024] + group_norm_bias[i / 1 % 1024];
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
    const float* matmul_weight = inputs[2].fp32();  // [1024, 128]
    const float* matmul_bias = inputs[3].fp32();  // [1024]
    const float* group_norm_weight = inputs[4].fp32();  // [1024]
    const float* group_norm_bias = inputs[5].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 8192 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, matmul_weight, matmul_bias, linear_out);

    // sigmoid
    float* sigmoid_out = scratch + 2048LL * instances;
    sigmoid_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, sigmoid_out);

    // mul
    float* mul_out = scratch + 4096LL * instances;
    mul_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, sigmoid_out, mul_out);

    // add
    float* add_out = scratch + 6144LL * instances;
    add_kernel<<<8 * instances, 256, 0, stream>>>(bias, mul_out, add_out);

    // native_group_norm
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(
        group_norm_weight, group_norm_bias, add_out, out);
    cudaFreeAsync(scratch, stream);
}
