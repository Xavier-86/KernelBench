#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__global__ void output_kernel(const float* x, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 66) return;
    x += instance * 2112;
    out += instance * 66;

    out[i] = reduce_mean(x + i / 33 * 1056 + i % 33, 32, 33);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 66 ||
        inputs[0].count != 2112) return;
    const float* x = inputs[0].fp32();  // [2, 32, 33]

    // mean
    float* out = output.fp32();
    output_kernel<<<instances, 128, 0, stream>>>(x, out);
}
