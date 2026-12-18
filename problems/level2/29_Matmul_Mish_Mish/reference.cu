#include "problem.cuh"

__device__ float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }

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

__global__ void mish_kernel(const float* linear_out, float* mish_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    mish_out += instance * 2048;

    mish_out[i] = linear_out[i] * tanhf(softplus(linear_out[i]));
}

__global__ void output_kernel(const float* mish_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    mish_out += instance * 2048;
    out += instance * 2048;

    out[i] = mish_out[i] * tanhf(softplus(mish_out[i]));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* linear_weight = inputs[1].fp32();  // [1024, 128]
    const float* linear_bias = inputs[2].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 4096 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, linear_weight, linear_bias, linear_out);

    // mish
    float* mish_out = scratch + 2048LL * instances;
    mish_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, mish_out);

    // mish
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(mish_out, out);
    cudaFreeAsync(scratch, stream);
}
