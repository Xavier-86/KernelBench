#include "problem.cuh"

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

__global__ void mul_kernel(const float* scale, const float* batch_norm_out, float* mul_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    scale += instance * 1;
    batch_norm_out += instance * 2048;
    mul_out += instance * 2048;

    mul_out[i] = scale[0] * batch_norm_out[i];
}

// Reduce eight warps. Only thread 0 uses the final result.
template<bool maximum>
__device__ float block_reduce(float v) {
    __shared__ float partial[8];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffff, v, offset);
        v = maximum ? fmaxf(v, other) : v + other;
    }
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < 8 ? partial[lane] : 0.f;
        for (int offset = 4; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xffffffff, v, offset);
            v = maximum ? fmaxf(v, other) : v + other;
        }
    }
    return v;
}

__global__ void row_softmax(const float* x, float* y, int cols) {
    __shared__ float peak, total;
    int lane = threadIdx.x;
    x += int64_t(blockIdx.x) * cols;
    y += int64_t(blockIdx.x) * cols;
    float top = -__int_as_float(0x7f800000);
    for (int i = lane; i < cols; i += 256) top = fmaxf(top, x[i]);
    top = block_reduce<true>(top);
    if (lane == 0) peak = top;
    __syncthreads();

    float sum = 0;
    for (int i = lane; i < cols; i += 256) sum += expf(x[i] - peak);
    sum = block_reduce<false>(sum);
    if (lane == 0) total = sum;
    __syncthreads();
    for (int i = lane; i < cols; i += 256) {
        y[i] = expf(x[i] - peak) / total;
    }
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
    const float* scale = inputs[1].fp32();  // [1]
    const float* gemm_weight = inputs[2].fp32();  // [1024, 128]
    const float* gemm_bias = inputs[3].fp32();  // [1024]
    const float* bn_weight = inputs[4].fp32();  // [1024]
    const float* bn_bias = inputs[5].fp32();  // [1024]
    const float* bn_running_mean = inputs[6].fp32();  // [1024]
    const float* bn_running_var = inputs[7].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6144 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, gemm_weight, gemm_bias, linear_out);

    // Normalize features or channels
    float* batch_norm_out = scratch + 2048LL * instances;
    batch_norm_kernel<<<8 * instances, 256, 0, stream>>>(
        bn_weight, bn_bias, bn_running_mean, bn_running_var, linear_out, batch_norm_out);

    // mul
    float* mul_out = scratch + 4096LL * instances;
    mul_kernel<<<8 * instances, 256, 0, stream>>>(scale, batch_norm_out, mul_out);

    // _softmax
    float* out = output.fp32();
    row_softmax<<<2 * instances, 256, 0, stream>>>(mul_out, out, 1024);
    cudaFreeAsync(scratch, stream);
}
