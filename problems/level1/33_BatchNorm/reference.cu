#include "problem.cuh"

__global__ void output_kernel(
    const float* x,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float* out) {
    int64_t instance = blockIdx.x / 132;
    int i = (blockIdx.x % 132) * blockDim.x + threadIdx.x;
    x += instance * 33792;
    bn_weight += instance * 16;
    bn_bias += instance * 16;
    bn_running_mean += instance * 16;
    bn_running_var += instance * 16;
    out += instance * 33792;

    int c = i / 1056 % 16;
    out[i] = (x[i] - bn_running_mean[c]) * rsqrtf(bn_running_var[c] + 1e-05f) * bn_weight[c] + bn_bias[c];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 33792 ||
        inputs[0].count != 33792 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16 ||
        inputs[5].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 16, 32, 33]
    const float* bn_weight = inputs[1].fp32();  // [16]
    const float* bn_bias = inputs[2].fp32();  // [16]
    const float* bn_running_mean = inputs[3].fp32();  // [16]
    const float* bn_running_var = inputs[4].fp32();  // [16]

    // Batch normalization with supplied statistics
    float* out = output.fp32();
    output_kernel<<<132 * instances, 256, 0, stream>>>(
        x, bn_weight, bn_bias, bn_running_mean, bn_running_var, out);
}
