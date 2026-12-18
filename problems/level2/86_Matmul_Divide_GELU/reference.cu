#include "problem.cuh"

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void linear_kernel(
    const float* x,
    const float* linear_weight,
    const float* linear_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    linear_weight += instance * 16384;
    linear_bias += instance * 128;
    linear_out += instance * 256;

    int row = i / 128 % 2, col = i % 128;
    int batch = i / 256;
    float sum = linear_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * linear_weight[batch * 16384 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void div_kernel(const float* linear_out, float* div_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    linear_out += instance * 256;
    div_out += instance * 256;

    div_out[i] = linear_out[i] / 10.0f;
}

__global__ void output_kernel(const float* div_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    div_out += instance * 256;
    out += instance * 256;

    out[i] = gelu(div_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* linear_weight = inputs[1].fp32();  // [128, 128]
    const float* linear_bias = inputs[2].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 512 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<instances, 256, 0, stream>>>(x, linear_weight, linear_bias, linear_out);

    // div
    float* div_out = scratch + 256LL * instances;
    div_kernel<<<instances, 256, 0, stream>>>(linear_out, div_out);

    // gelu
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(div_out, out);
    cudaFreeAsync(scratch, stream);
}
