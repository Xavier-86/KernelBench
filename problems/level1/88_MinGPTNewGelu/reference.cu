#include "problem.cuh"

__global__ void mul_kernel(const float* x, float* mul_out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    x += instance * 514;
    mul_out += instance * 514;

    mul_out[i] = x[i] * 0.5f;
}

__global__ void pow_kernel(const float* x, float* pow_out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    x += instance * 514;
    pow_out += instance * 514;

    pow_out[i] = powf(x[i], 3.0f);
}

__global__ void mul_out_2_kernel(const float* pow_out, float* mul_out_2) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    pow_out += instance * 514;
    mul_out_2 += instance * 514;

    mul_out_2[i] = pow_out[i] * 0.044715f;
}

__global__ void add_kernel(const float* x, const float* mul_out_2, float* add_out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    x += instance * 514;
    mul_out_2 += instance * 514;
    add_out += instance * 514;

    add_out[i] = x[i] + mul_out_2[i];
}

__global__ void mul_out_3_kernel(const float* add_out, float* mul_out_3) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    add_out += instance * 514;
    mul_out_3 += instance * 514;

    mul_out_3[i] = add_out[i] * 0.7978845608028654f;
}

__global__ void tanh_kernel(const float* mul_out_3, float* tanh_out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    mul_out_3 += instance * 514;
    tanh_out += instance * 514;

    tanh_out[i] = tanhf(mul_out_3[i]);
}

__global__ void add_out_2_kernel(const float* tanh_out, float* add_out_2) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    tanh_out += instance * 514;
    add_out_2 += instance * 514;

    add_out_2[i] = tanh_out[i] + 1.0f;
}

__global__ void output_kernel(const float* mul_out, const float* add_out_2, float* out) {
    int64_t instance = blockIdx.x / 3;
    int i = (blockIdx.x % 3) * blockDim.x + threadIdx.x;
    if (i >= 514) return;
    mul_out += instance * 514;
    add_out_2 += instance * 514;
    out += instance * 514;

    out[i] = mul_out[i] * add_out_2[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 514 ||
        inputs[0].count != 514) return;
    const float* x = inputs[0].fp32();  // [2, 257]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 3598 * instances, stream) != cudaSuccess)
        return;

    // mul
    float* mul_out = scratch;
    mul_kernel<<<3 * instances, 256, 0, stream>>>(x, mul_out);

    // pow
    float* pow_out = scratch + 514LL * instances;
    pow_kernel<<<3 * instances, 256, 0, stream>>>(x, pow_out);

    // mul
    float* mul_out_2 = scratch + 1028LL * instances;
    mul_out_2_kernel<<<3 * instances, 256, 0, stream>>>(pow_out, mul_out_2);

    // add
    float* add_out = scratch + 1542LL * instances;
    add_kernel<<<3 * instances, 256, 0, stream>>>(x, mul_out_2, add_out);

    // mul
    float* mul_out_3 = scratch + 2056LL * instances;
    mul_out_3_kernel<<<3 * instances, 256, 0, stream>>>(add_out, mul_out_3);

    // tanh
    float* tanh_out = scratch + 2570LL * instances;
    tanh_kernel<<<3 * instances, 256, 0, stream>>>(mul_out_3, tanh_out);

    // add
    float* add_out_2 = scratch + 3084LL * instances;
    add_out_2_kernel<<<3 * instances, 256, 0, stream>>>(tanh_out, add_out_2);

    // mul
    float* out = output.fp32();
    output_kernel<<<3 * instances, 256, 0, stream>>>(mul_out, add_out_2, out);
    cudaFreeAsync(scratch, stream);
}
