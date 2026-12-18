#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__global__ void mul_kernel(const float* predictions, const float* targets, float* mul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 4) return;
    predictions += instance * 4;
    targets += instance * 2;
    mul_out += instance * 4;

    mul_out[i] = predictions[i] * targets[i / 1 % 2];
}

__global__ void rsub_kernel(const float* mul_out, float* rsub_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 4) return;
    mul_out += instance * 4;
    rsub_out += instance * 4;

    rsub_out[i] = 1.0f - mul_out[i];
}

__global__ void clamp_kernel(const float* rsub_out, float* clamp_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 4) return;
    rsub_out += instance * 4;
    clamp_out += instance * 4;

    clamp_out[i] = fminf(3e+38f, fmaxf(0.0f, rsub_out[i]));
}

__global__ void output_kernel(const float* clamp_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    clamp_out += instance * 4;
    out += instance * 1;

    out[i] = reduce_mean(clamp_out + i / 1 * 4 + i % 1, 4, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1 ||
        inputs[0].count != 4 ||
        inputs[1].count != 2) return;
    const float* predictions = inputs[0].fp32();  // [2, 2]
    const float* targets = inputs[1].fp32();  // [2]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 12 * instances, stream) != cudaSuccess)
        return;

    // mul
    float* mul_out = scratch;
    mul_kernel<<<instances, 32, 0, stream>>>(predictions, targets, mul_out);

    // rsub
    float* rsub_out = scratch + 4LL * instances;
    rsub_kernel<<<instances, 32, 0, stream>>>(mul_out, rsub_out);

    // clamp
    float* clamp_out = scratch + 8LL * instances;
    clamp_kernel<<<instances, 32, 0, stream>>>(rsub_out, clamp_out);

    // mean
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(clamp_out, out);
    cudaFreeAsync(scratch, stream);
}
