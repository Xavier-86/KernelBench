#include "problem.cuh"

__global__ void output_kernel(const float* x, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    out += instance * 256;

    float sum = 0;
    for (int j = i - i % 128; j < i; ++j) sum += x[j];
    out[i] = sum;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256) return;
    const float* x = inputs[0].fp32();  // [2, 128]

    // exclusive_sum
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(x, out);
}
