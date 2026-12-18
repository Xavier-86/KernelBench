#include "problem.cuh"

__device__ double reduce_sum(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum;
}

__global__ void log_kernel(const float* predictions, float* log_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    predictions += instance * 256;
    log_out += instance * 256;

    log_out[i] = logf(predictions[i]);
}

__global__ void mul_kernel(const float* targets, const float* log_out, float* mul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    targets += instance * 256;
    log_out += instance * 256;
    mul_out += instance * 256;

    mul_out[i] = targets[i] * log_out[i];
}

__global__ void xlogy_kernel(const float* targets, float* xlogy_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    targets += instance * 256;
    xlogy_out += instance * 256;

    xlogy_out[i] = targets[i] * logf(targets[i]);
}

__global__ void sub_kernel(const float* mul_out, const float* xlogy_out, float* sub_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    mul_out += instance * 256;
    xlogy_out += instance * 256;
    sub_out += instance * 256;

    sub_out[i] = xlogy_out[i] - mul_out[i];
}

__global__ void sum_kernel(const float* sub_out, float* sum_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    sub_out += instance * 256;
    sum_out += instance * 1;

    sum_out[i] = reduce_sum(sub_out + i / 1 * 256 + i % 1, 256, 1);
}

__global__ void output_kernel(const float* sum_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    sum_out += instance * 1;
    out += instance * 1;

    out[i] = sum_out[i] / 2.0f;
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
    if (cudaMallocAsync(&scratch, sizeof(float) * 1025 * instances, stream) != cudaSuccess)
        return;

    // log
    float* log_out = scratch;
    log_kernel<<<instances, 256, 0, stream>>>(predictions, log_out);

    // mul
    float* mul_out = scratch + 256LL * instances;
    mul_kernel<<<instances, 256, 0, stream>>>(targets, log_out, mul_out);

    // xlogy
    float* xlogy_out = scratch + 512LL * instances;
    xlogy_kernel<<<instances, 256, 0, stream>>>(targets, xlogy_out);

    // sub
    float* sub_out = scratch + 768LL * instances;
    sub_kernel<<<instances, 256, 0, stream>>>(mul_out, xlogy_out, sub_out);

    // sum
    float* sum_out = scratch + 1024LL * instances;
    sum_kernel<<<instances, 32, 0, stream>>>(sub_out, sum_out);

    // div
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(sum_out, out);
    cudaFreeAsync(scratch, stream);
}
