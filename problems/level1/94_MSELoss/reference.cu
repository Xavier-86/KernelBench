#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__global__ void sub_kernel(const float* predictions, const float* targets, float* sub_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    predictions += instance * 256;
    targets += instance * 256;
    sub_out += instance * 256;

    sub_out[i] = predictions[i] - targets[i];
}

__global__ void pow_kernel(const float* sub_out, float* pow_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    sub_out += instance * 256;
    pow_out += instance * 256;

    pow_out[i] = powf(sub_out[i], 2.0f);
}

__global__ void output_kernel(const float* pow_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    pow_out += instance * 256;
    out += instance * 1;

    out[i] = reduce_mean(pow_out + i / 1 * 256 + i % 1, 256, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256) return;
    const float* predictions = inputs[0].fp32();  // [2, 128]
    const float* targets = inputs[1].fp32();  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 512 * instances, stream) != cudaSuccess)
        return;

    // sub
    float* sub_out = scratch;
    sub_kernel<<<instances, 256, 0, stream>>>(predictions, targets, sub_out);

    // pow
    float* pow_out = scratch + 256LL * instances;
    pow_kernel<<<instances, 256, 0, stream>>>(sub_out, pow_out);

    // mean
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(pow_out, out);
    cudaFreeAsync(scratch, stream);
}
