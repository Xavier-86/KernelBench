#include "problem.cuh"

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void linear_kernel(
    const float* x,
    const float* linear_weight,
    const float* linear_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    linear_weight += instance * 131072;
    linear_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = linear_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * linear_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void gelu_kernel(const float* linear_out, float* gelu_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    linear_out += instance * 2048;
    gelu_out += instance * 2048;

    gelu_out[i] = gelu(linear_out[i]);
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
        inputs[1].count != 131072 ||
        inputs[2].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* linear_weight = inputs[1].fp32();  // [1024, 128]
    const float* linear_bias = inputs[2].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 4096 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, linear_weight, linear_bias, linear_out);

    // gelu
    float* gelu_out = scratch + 2048LL * instances;
    gelu_kernel<<<8 * instances, 256, 0, stream>>>(linear_out, gelu_out);

    // _softmax
    float* out = output.fp32();
    row_softmax<<<2 * instances, 256, 0, stream>>>(gelu_out, out, 1024);
    cudaFreeAsync(scratch, stream);
}
