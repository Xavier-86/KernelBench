#include "problem.cuh"

__device__ double reduce_logsumexp(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    double peak = x[best * stride];
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += exp(x[j * stride] - peak);
    return peak + log(sum);
}

__device__ float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }

__global__ void linear_kernel(
    const float* x,
    const float* matmul_weight,
    const float* matmul_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    x += instance * 256;
    matmul_weight += instance * 16384;
    matmul_bias += instance * 128;
    linear_out += instance * 256;

    int row = i / 128 % 2, col = i % 128;
    int batch = i / 256;
    float sum = matmul_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * matmul_weight[batch * 16384 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void mul_kernel(const float* linear_out, float* mul_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    linear_out += instance * 256;
    mul_out += instance * 256;

    mul_out[i] = linear_out[i] * 2.0f;
}

__global__ void add_kernel(const float* mul_out, float* add_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    mul_out += instance * 256;
    add_out += instance * 256;

    add_out[i] = mul_out[i] + mul_out[i];
}

__global__ void clamp_kernel(const float* add_out, float* clamp_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    add_out += instance * 256;
    clamp_out += instance * 256;

    clamp_out[i] = fminf(10.0f, fmaxf(-10.0f, add_out[i]));
}

__global__ void logsumexp_kernel(const float* clamp_out, float* logsumexp_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    clamp_out += instance * 256;
    logsumexp_out += instance * 2;

    logsumexp_out[i] = reduce_logsumexp(clamp_out + i / 1 * 128 + i % 1, 128, 1);
}

__global__ void mish_kernel(const float* logsumexp_out, float* mish_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    logsumexp_out += instance * 2;
    mish_out += instance * 2;

    mish_out[i] = logsumexp_out[i] * tanhf(softplus(logsumexp_out[i]));
}

__global__ void output_kernel(const float* logsumexp_out, const float* mish_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    logsumexp_out += instance * 2;
    mish_out += instance * 2;
    out += instance * 2;

    out[i] = logsumexp_out[i] * mish_out[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 256 ||
        inputs[1].count != 16384 ||
        inputs[2].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* matmul_weight = inputs[1].fp32();  // [128, 128]
    const float* matmul_bias = inputs[2].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 1028 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<instances, 256, 0, stream>>>(x, matmul_weight, matmul_bias, linear_out);

    // mul
    float* mul_out = scratch + 256LL * instances;
    mul_kernel<<<instances, 256, 0, stream>>>(linear_out, mul_out);

    // add
    float* add_out = scratch + 512LL * instances;
    add_kernel<<<instances, 256, 0, stream>>>(mul_out, add_out);

    // clamp
    float* clamp_out = scratch + 768LL * instances;
    clamp_kernel<<<instances, 256, 0, stream>>>(add_out, clamp_out);

    // logsumexp
    float* logsumexp_out = scratch + 1024LL * instances;
    logsumexp_kernel<<<instances, 32, 0, stream>>>(clamp_out, logsumexp_out);

    // mish
    float* mish_out = scratch + 1026LL * instances;
    mish_kernel<<<instances, 32, 0, stream>>>(logsumexp_out, mish_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(logsumexp_out, mish_out, out);
    cudaFreeAsync(scratch, stream);
}
