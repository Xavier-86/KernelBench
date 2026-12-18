#include "problem.cuh"

__device__ double reduce_norm(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += double(x[j * stride]) * x[j * stride];
    return sqrt(sum);
}

__global__ void linalg_vector_norm_kernel(const float* x, float* linalg_vector_norm_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    x += instance * 33792;
    linalg_vector_norm_out += instance * 1;

    linalg_vector_norm_out[i] = reduce_norm(x + i / 1 * 33792 + i % 1, 33792, 1);
}

__global__ void output_kernel(const float* x, const float* linalg_vector_norm_out, float* out) {
    int64_t instance = blockIdx.x / 132;
    int i = (blockIdx.x % 132) * blockDim.x + threadIdx.x;
    x += instance * 33792;
    linalg_vector_norm_out += instance * 1;
    out += instance * 33792;

    out[i] = x[i] / linalg_vector_norm_out[0];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 33792 ||
        inputs[0].count != 33792) return;
    const float* x = inputs[0].fp32();  // [2, 16, 32, 33]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 1 * instances, stream) != cudaSuccess)
        return;

    // linalg_vector_norm
    float* linalg_vector_norm_out = scratch;
    linalg_vector_norm_kernel<<<instances, 32, 0, stream>>>(x, linalg_vector_norm_out);

    // div
    float* out = output.fp32();
    output_kernel<<<132 * instances, 256, 0, stream>>>(x, linalg_vector_norm_out, out);
    cudaFreeAsync(scratch, stream);
}
