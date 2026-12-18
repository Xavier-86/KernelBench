#include "problem.cuh"

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void linear_kernel(
    const float* x,
    const float* gemm_weight,
    const float* gemm_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    gemm_weight += instance * 131072;
    gemm_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = gemm_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * gemm_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void sigmoid_kernel(const float* linear_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    sigmoid_out += instance * 2048;

    sigmoid_out[i] = sigmoid(linear_out[i]);
}

__global__ void mul_kernel(const float* linear_out, const float* sigmoid_out, float* mul_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    sigmoid_out += instance * 2048;
    mul_out += instance * 2048;

    mul_out[i] = linear_out[i] * sigmoid_out[i];
}

__global__ void div_kernel(const float* mul_out, float* div_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    mul_out += instance * 2048;
    div_out += instance * 2048;

    div_out[i] = mul_out[i] / 2.0f;
}

__global__ void clamp_kernel(const float* div_out, float* clamp_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    div_out += instance * 2048;
    clamp_out += instance * 2048;

    clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, div_out[i]));
}

__global__ void tanh_kernel(const float* clamp_out, float* tanh_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    clamp_out += instance * 2048;
    tanh_out += instance * 2048;

    tanh_out[i] = tanhf(clamp_out[i]);
}

__global__ void output_kernel(const float* tanh_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    tanh_out += instance * 2048;
    out += instance * 2048;

    out[i] = fminf(1.0f, fmaxf(-1.0f, tanh_out[i]));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* gemm_weight = inputs[1].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[2].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 12288 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // sigmoid
    float* sigmoid_out = scratch + 2048LL * instances;
    sigmoid_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, sigmoid_out);

    // mul
    float* mul_out = scratch + 4096LL * instances;
    mul_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, sigmoid_out, mul_out);

    // div
    float* div_out = scratch + 6144LL * instances;
    div_kernel<<<8 * instances, 256, 0, stream>>>(mul_out, div_out);

    // clamp
    float* clamp_out = scratch + 8192LL * instances;
    clamp_kernel<<<8 * instances, 256, 0, stream>>>(div_out, clamp_out);

    // tanh
    float* tanh_out = scratch + 10240LL * instances;
    tanh_kernel<<<8 * instances, 256, 0, stream>>>(clamp_out, tanh_out);

    // clamp
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(tanh_out, out);
    cudaFreeAsync(scratch, stream);
}
