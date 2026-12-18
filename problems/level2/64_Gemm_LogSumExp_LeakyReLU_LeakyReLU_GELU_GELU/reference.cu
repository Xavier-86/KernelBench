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

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void linear_kernel(
    const float* x,
    const float* linear_weight,
    const float* linear_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    linear_weight += instance * 131072;
    linear_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = linear_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * linear_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void logsumexp_kernel(const float* linear_out, float* logsumexp_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    linear_out += instance * 2048;
    logsumexp_out += instance * 2;

    logsumexp_out[i] = reduce_logsumexp(linear_out + i / 1 * 1024 + i % 1, 1024, 1);
}

__global__ void leaky_relu_kernel(const float* logsumexp_out, float* leaky_relu_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    logsumexp_out += instance * 2;
    leaky_relu_out += instance * 2;

    leaky_relu_out[i] = logsumexp_out[i] >= 0 ? logsumexp_out[i] : 0.01f * logsumexp_out[i];
}

__global__ void leaky_relu_out_2_kernel(const float* leaky_relu_out, float* leaky_relu_out_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    leaky_relu_out += instance * 2;
    leaky_relu_out_2 += instance * 2;

    leaky_relu_out_2[i] = leaky_relu_out[i] >= 0 ? leaky_relu_out[i] : 0.01f * leaky_relu_out[i];
}

__global__ void gelu_kernel(const float* leaky_relu_out_2, float* gelu_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    leaky_relu_out_2 += instance * 2;
    gelu_out += instance * 2;

    gelu_out[i] = gelu(leaky_relu_out_2[i]);
}

__global__ void output_kernel(const float* gelu_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    gelu_out += instance * 2;
    out += instance * 2;

    out[i] = gelu(gelu_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* linear_weight = inputs[1].fp32();  // [1024, 128]
    const float* linear_bias = inputs[2].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 2056 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, linear_weight, linear_bias, linear_out);

    // logsumexp
    float* logsumexp_out = scratch + 2048LL * instances;
    logsumexp_kernel<<<instances, 32, 0, stream>>>(linear_out, logsumexp_out);

    // leaky_relu
    float* leaky_relu_out = scratch + 2050LL * instances;
    leaky_relu_kernel<<<instances, 32, 0, stream>>>(logsumexp_out, leaky_relu_out);

    // leaky_relu
    float* leaky_relu_out_2 = scratch + 2052LL * instances;
    leaky_relu_out_2_kernel<<<instances, 32, 0, stream>>>(leaky_relu_out, leaky_relu_out_2);

    // gelu
    float* gelu_out = scratch + 2054LL * instances;
    gelu_kernel<<<instances, 32, 0, stream>>>(leaky_relu_out_2, gelu_out);

    // gelu
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(gelu_out, out);
    cudaFreeAsync(scratch, stream);
}
