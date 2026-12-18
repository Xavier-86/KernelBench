#include "problem.cuh"

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void linear_kernel(
    const float* x,
    const float* matmul_weight,
    const float* matmul_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    matmul_weight += instance * 131072;
    matmul_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = matmul_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * matmul_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void add_kernel(const float* add_value, const float* linear_out, float* add_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    add_value += instance * 1024;
    linear_out += instance * 2048;
    add_out += instance * 2048;

    add_out[i] = linear_out[i] + add_value[i / 1 % 1024];
}

__global__ void sigmoid_kernel(const float* add_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    add_out += instance * 2048;
    sigmoid_out += instance * 2048;

    sigmoid_out[i] = sigmoid(add_out[i]);
}

__global__ void mul_kernel(const float* add_out, const float* sigmoid_out, float* mul_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    add_out += instance * 2048;
    sigmoid_out += instance * 2048;
    mul_out += instance * 2048;

    mul_out[i] = sigmoid_out[i] * add_out[i];
}

__global__ void tanh_kernel(const float* mul_out, float* tanh_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    mul_out += instance * 2048;
    tanh_out += instance * 2048;

    tanh_out[i] = tanhf(mul_out[i]);
}

__global__ void gelu_kernel(const float* tanh_out, float* gelu_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    tanh_out += instance * 2048;
    gelu_out += instance * 2048;

    gelu_out[i] = gelu(tanh_out[i]);
}

__global__ void output_kernel(const float* gelu_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    gelu_out += instance * 2048;
    out += instance * 2048;

    out[i] = fminf(1.0f, fmaxf(-1.0f, gelu_out[i]));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1024 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* add_value = inputs[1].fp32();  // [1024]
    const float* matmul_weight = inputs[2].fp32();  // [1024, 128]
    const float* matmul_bias = inputs[3].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 12288 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, matmul_weight, matmul_bias, linear_out);

    // add
    float* add_out = scratch + 2048LL * instances;
    add_kernel<<<8 * instances, 256, 0, stream>>>(add_value, linear_out, add_out);

    // sigmoid
    float* sigmoid_out = scratch + 4096LL * instances;
    sigmoid_kernel<<<8 * instances, 256, 0, stream>>>(add_out, sigmoid_out);

    // mul
    float* mul_out = scratch + 6144LL * instances;
    mul_kernel<<<8 * instances, 256, 0, stream>>>(add_out, sigmoid_out, mul_out);

    // tanh
    float* tanh_out = scratch + 8192LL * instances;
    tanh_kernel<<<8 * instances, 256, 0, stream>>>(mul_out, tanh_out);

    // gelu
    float* gelu_out = scratch + 10240LL * instances;
    gelu_kernel<<<8 * instances, 256, 0, stream>>>(tanh_out, gelu_out);

    // hardtanh
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(gelu_out, out);
    cudaFreeAsync(scratch, stream);
}
