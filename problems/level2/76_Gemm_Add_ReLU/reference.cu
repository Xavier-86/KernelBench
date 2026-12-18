#include "problem.cuh"

__global__ void matmul_kernel(const float* x, const float* gemm_weight, float* matmul_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    gemm_weight += instance * 131072;
    matmul_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = 0;
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * gemm_weight[batch * 131072 + j * 1 + col * 128];
    matmul_out[i] = sum;
}

__global__ void add_kernel(const float* bias, const float* matmul_out, float* add_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    bias += instance * 1024;
    matmul_out += instance * 2048;
    add_out += instance * 2048;

    add_out[i] = matmul_out[i] + bias[i / 1 % 1024];
}

__global__ void output_kernel(const float* add_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    add_out += instance * 2048;
    out += instance * 2048;

    out[i] = fmaxf(0.f, add_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* bias = inputs[1].fp32();  // [1024]
    const float* gemm_weight = inputs[2].fp32();  // [1024, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 4096 * instances, stream) != cudaSuccess)
        return;

    // mm
    float* matmul_out = scratch;
    matmul_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, matmul_out);

    // add
    float* add_out = scratch + 2048LL * instances;
    add_kernel<<<8 * instances, 256, 0, stream>>>(bias, matmul_out, add_out);

    // relu
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(add_out, out);
    cudaFreeAsync(scratch, stream);
}
