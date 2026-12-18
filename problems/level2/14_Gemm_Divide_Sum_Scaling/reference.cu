#include "problem.cuh"

__device__ double reduce_sum(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum;
}

__global__ void matmul_kernel(const float* x, const float* weight, float* matmul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    weight += instance * 16384;
    matmul_out += instance * 256;

    int row = i / 128 % 2, col = i % 128;
    int batch = i / 256;
    float sum = 0;
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * weight[batch * 16384 + j * 1 + col * 128];
    matmul_out[i] = sum;
}

__global__ void div_kernel(const float* matmul_out, float* div_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    matmul_out += instance * 256;
    div_out += instance * 256;

    div_out[i] = matmul_out[i] / 2.0f;
}

__global__ void sum_kernel(const float* div_out, float* sum_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    div_out += instance * 256;
    sum_out += instance * 2;

    sum_out[i] = reduce_sum(div_out + i / 1 * 128 + i % 1, 128, 1);
}

__global__ void output_kernel(const float* sum_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    sum_out += instance * 2;
    out += instance * 2;

    out[i] = sum_out[i] * 1.5f;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* weight = inputs[1].fp32();  // [128, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 514 * instances, stream) != cudaSuccess)
        return;

    // mm
    float* matmul_out = scratch;
    matmul_kernel<<<instances, 256, 0, stream>>>(x, weight, matmul_out);

    // div
    float* div_out = scratch + 256LL * instances;
    div_kernel<<<instances, 256, 0, stream>>>(matmul_out, div_out);

    // sum
    float* sum_out = scratch + 512LL * instances;
    sum_kernel<<<instances, 32, 0, stream>>>(div_out, sum_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(sum_out, out);
    cudaFreeAsync(scratch, stream);
}
