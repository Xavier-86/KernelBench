#include "problem.cuh"

__global__ void output_kernel(const float* x, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    out += instance * 256;

    float acc = 1;
    for (int j = i - i % 128; j <= i; ++j) acc *= x[j];
    out[i] = acc;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256) return;
    const float* x = inputs[0].fp32();  // [2, 128]

    // cumprod
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(x, out);
}
