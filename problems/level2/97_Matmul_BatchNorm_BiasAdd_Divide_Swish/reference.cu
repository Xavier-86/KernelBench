#include "problem.cuh"

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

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

__global__ void batch_norm_kernel(
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* linear_out,
    float* batch_norm_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    bn_weight += instance * 1024;
    bn_bias += instance * 1024;
    bn_running_mean += instance * 1024;
    bn_running_var += instance * 1024;
    linear_out += instance * 2048;
    batch_norm_out += instance * 2048;

    int c = i / 1 % 1024;
    batch_norm_out[i] = (linear_out[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
}

__global__ void add_kernel(const float* bias, const float* batch_norm_out, float* add_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    bias += instance * 1;
    batch_norm_out += instance * 2048;
    add_out += instance * 2048;

    add_out[i] = batch_norm_out[i] + bias[0];
}

__global__ void div_kernel(const float* add_out, float* div_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    add_out += instance * 2048;
    div_out += instance * 2048;

    div_out[i] = add_out[i] / 1.0f;
}

__global__ void sigmoid_kernel(const float* div_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    div_out += instance * 2048;
    sigmoid_out += instance * 2048;

    sigmoid_out[i] = sigmoid(div_out[i]);
}

__global__ void output_kernel(const float* div_out, const float* sigmoid_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    div_out += instance * 2048;
    sigmoid_out += instance * 2048;
    out += instance * 2048;

    out[i] = div_out[i] * sigmoid_out[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 1 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024 ||
        inputs[4].count != 1024 ||
        inputs[5].count != 1024 ||
        inputs[6].count != 1024 ||
        inputs[7].count != 1024 ||
        inputs[8].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* bias = inputs[1].fp32();  // [1]
    const float* matmul_weight = inputs[2].fp32();  // [1024, 128]
    const float* matmul_bias = inputs[3].fp32();  // [1024]
    const float* bn_weight = inputs[4].fp32();  // [1024]
    const float* bn_bias = inputs[5].fp32();  // [1024]
    const float* bn_running_mean = inputs[6].fp32();  // [1024]
    const float* bn_running_var = inputs[7].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 10240 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, matmul_weight, matmul_bias, linear_out);

    // Normalize features or channels
    float* batch_norm_out = scratch + 2048LL * instances;
    batch_norm_kernel<<<8 * instances, 256, 0, stream>>>(
        bn_weight, bn_bias, bn_running_mean, bn_running_var, linear_out, batch_norm_out);

    // add
    float* add_out = scratch + 4096LL * instances;
    add_kernel<<<8 * instances, 256, 0, stream>>>(bias, batch_norm_out, add_out);

    // div
    float* div_out = scratch + 6144LL * instances;
    div_kernel<<<8 * instances, 256, 0, stream>>>(add_out, div_out);

    // sigmoid
    float* sigmoid_out = scratch + 8192LL * instances;
    sigmoid_kernel<<<8 * instances, 256, 0, stream>>>(div_out, sigmoid_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(div_out, sigmoid_out, out);
    cudaFreeAsync(scratch, stream);
}
