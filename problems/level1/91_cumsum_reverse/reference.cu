#include "problem.cuh"

__global__ void flip_kernel(const float* x, float* flip_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    flip_out += instance * 256;

    flip_out[i] = x[i / 128 * 128 + 127 - i % 128];
}

__global__ void cumsum_kernel(const float* flip_out, float* cumsum_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    flip_out += instance * 256;
    cumsum_out += instance * 256;

    float acc = 0;
    for (int j = i - i % 128; j <= i; ++j) acc += flip_out[j];
    cumsum_out[i] = acc;
}

__global__ void output_kernel(const float* cumsum_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    cumsum_out += instance * 256;
    out += instance * 256;

    out[i] = cumsum_out[i / 128 * 128 + 127 - i % 128];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 512 * instances, stream) != cudaSuccess)
        return;

    // flip
    float* flip_out = scratch;
    flip_kernel<<<instances, 256, 0, stream>>>(x, flip_out);

    // cumsum
    float* cumsum_out = scratch + 256LL * instances;
    cumsum_kernel<<<instances, 256, 0, stream>>>(flip_out, cumsum_out);

    // flip
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(cumsum_out, out);
    cudaFreeAsync(scratch, stream);
}
