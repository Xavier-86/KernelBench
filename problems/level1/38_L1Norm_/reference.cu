#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__global__ void abs_kernel(const float* x, float* abs_out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    x += instance * 514;
    abs_out += instance * 514;

    abs_out[i] = fabsf(x[i]);
}

__global__ void mean_kernel(const float* abs_out, float* mean_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    abs_out += instance * 514;
    mean_out += instance * 2;

    mean_out[i] = reduce_mean(abs_out + i / 1 * 257 + i % 1, 257, 1);
}

__global__ void output_kernel(const float* x, const float* mean_out, float* out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    x += instance * 514;
    mean_out += instance * 2;
    out += instance * 514;

    out[i] = x[i] / mean_out[i / 257 % 2];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const float* x = inputs[0].fp32();  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 516 * instances, stream) != cudaSuccess)
        return;

    // abs
    float* abs_out = scratch;
    abs_kernel<<<3 * instances, 256, 0, stream>>>(x, abs_out);

    // mean
    float* mean_out = scratch + 514LL * instances;
    mean_kernel<<<instances, 32, 0, stream>>>(abs_out, mean_out);

    // div
    float* out = output.fp32();
    output_kernel<<<3 * instances, 256, 0, stream>>>(x, mean_out, out);
    cudaFreeAsync(scratch, stream);
}
