#include "problem.cuh"

__global__ void mul_kernel(const float* x, const bool* mask, float* mul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    mask += instance * 256;
    mul_out += instance * 256;

    mul_out[i] = x[i] * mask[i];
}

__global__ void output_kernel(const float* mul_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    mul_out += instance * 256;
    out += instance * 256;

    float acc = 0;
    for (int j = i - i % 128; j <= i; ++j) acc += mul_out[j];
    out[i] = acc;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const bool* mask = static_cast<const bool*>(inputs[1].data);  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 256 * instances, stream) != cudaSuccess)
        return;

    // mul
    float* mul_out = scratch;
    mul_kernel<<<instances, 256, 0, stream>>>(x, mask, mul_out);

    // cumsum
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(mul_out, out);
    cudaFreeAsync(scratch, stream);
}
