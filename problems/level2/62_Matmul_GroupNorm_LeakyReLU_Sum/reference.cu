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

__global__ void linear_kernel(
    const float* x,
    const float* fc_weight,
    const float* fc_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    fc_weight += instance * 131072;
    fc_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = fc_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * fc_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void group_norm_kernel(
    const float* gn_weight,
    const float* gn_bias,
    const float* linear_out,
    float* group_norm_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    gn_weight += instance * 1024;
    gn_bias += instance * 1024;
    linear_out += instance * 2048;
    group_norm_out += instance * 2048;

    group_norm_out[i] = normalize(linear_out + i / 2 * 2, 2, i % 2, 1e-05f) * gn_weight[i / 1 % 1024] + gn_bias[i / 1 % 1024];
}

__global__ void leaky_relu_kernel(const float* group_norm_out, float* leaky_relu_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    group_norm_out += instance * 2048;
    leaky_relu_out += instance * 2048;

    leaky_relu_out[i] = group_norm_out[i] >= 0 ? group_norm_out[i] : 0.01f * group_norm_out[i];
}

__global__ void output_kernel(const float* leaky_relu_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    leaky_relu_out += instance * 2048;
    out += instance * 2048;

    out[i] = leaky_relu_out[i] + leaky_relu_out[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* fc_weight = inputs[1].fp32();  // [1024, 128]
    const float* fc_bias = inputs[2].fp32();  // [1024]
    const float* gn_weight = inputs[3].fp32();  // [1024]
    const float* gn_bias = inputs[4].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6144 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, fc_weight, fc_bias, linear_out);

    // native_group_norm
    float* group_norm_out = scratch + 2048LL * instances;
    group_norm_kernel<<<8 * instances, 256, 0, stream>>>(
        gn_weight, gn_bias, linear_out, group_norm_out);

    // leaky_relu
    float* leaky_relu_out = scratch + 4096LL * instances;
    leaky_relu_kernel<<<8 * instances, 256, 0, stream>>>(group_norm_out, leaky_relu_out);

    // add
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(leaky_relu_out, out);
    cudaFreeAsync(scratch, stream);
}
