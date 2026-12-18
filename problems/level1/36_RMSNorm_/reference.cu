#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__global__ void pow_kernel(const float* x, float* pow_out) {
    int64_t instance = blockIdx.x / 132;
    int i = (blockIdx.x % 132) * blockDim.x + threadIdx.x;
    x += instance * 33792;
    pow_out += instance * 33792;

    pow_out[i] = powf(x[i], 2.0f);
}

__global__ void mean_kernel(const float* pow_out, float* mean_out) {
    int64_t instance = blockIdx.x / 9;
    int i = (blockIdx.x % 9) * blockDim.x + threadIdx.x;
    if (i >= 2112) return;
    pow_out += instance * 33792;
    mean_out += instance * 2112;

    mean_out[i] = reduce_mean(pow_out + i / 1056 * 16896 + i % 1056, 16, 1056);
}

__global__ void add_kernel(const float* mean_out, float* add_out) {
    int64_t instance = blockIdx.x / 9;
    int i = (blockIdx.x % 9) * blockDim.x + threadIdx.x;
    if (i >= 2112) return;
    mean_out += instance * 2112;
    add_out += instance * 2112;

    add_out[i] = mean_out[i] + 1e-05f;
}

__global__ void sqrt_kernel(const float* add_out, float* sqrt_out) {
    int64_t instance = blockIdx.x / 9;
    int i = (blockIdx.x % 9) * blockDim.x + threadIdx.x;
    if (i >= 2112) return;
    add_out += instance * 2112;
    sqrt_out += instance * 2112;

    sqrt_out[i] = sqrtf(add_out[i]);
}

__global__ void output_kernel(const float* x, const float* sqrt_out, float* out) {
    int64_t instance = blockIdx.x / 132;
    int i = (blockIdx.x % 132) * blockDim.x + threadIdx.x;
    x += instance * 33792;
    sqrt_out += instance * 2112;
    out += instance * 33792;

    out[i] = x[i] / sqrt_out[i / 16896 * 1056 + i % 1056];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    const float* x = inputs[0].fp32();  // [2, 16, 32, 33]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 40128 * instances, stream) != cudaSuccess)
        return;

    // pow
    float* pow_out = scratch;
    pow_kernel<<<132 * instances, 256, 0, stream>>>(x, pow_out);

    // mean
    float* mean_out = scratch + 33792LL * instances;
    mean_kernel<<<9 * instances, 256, 0, stream>>>(pow_out, mean_out);

    // add
    float* add_out = scratch + 35904LL * instances;
    add_kernel<<<9 * instances, 256, 0, stream>>>(mean_out, add_out);

    // sqrt
    float* sqrt_out = scratch + 38016LL * instances;
    sqrt_kernel<<<9 * instances, 256, 0, stream>>>(add_out, sqrt_out);

    // div
    float* out = output.fp32();
    output_kernel<<<132 * instances, 256, 0, stream>>>(x, sqrt_out, out);
    cudaFreeAsync(scratch, stream);
}
