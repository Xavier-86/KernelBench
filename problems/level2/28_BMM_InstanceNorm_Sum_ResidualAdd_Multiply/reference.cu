#include "problem.cuh"

// Reduce eight warps. Only thread 0 uses the final result.
__device__ float block_reduce(float v) {
    __shared__ float partial[8];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffff, v, offset);
        v = v + other;
    }
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < 8 ? partial[lane] : 0.f;
        for (int offset = 4; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xffffffff, v, offset);
            v = v + other;
        }
    }
    return v;
}

__global__ void group_norm(const float* x, float* y) {
    constexpr int group_size = 1024;
    __shared__ float mean, inv_std;
    int64_t base = int64_t(blockIdx.x) * group_size;
    float sum = 0;
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) sum += x[base + j];
    sum = block_reduce(sum);
    if (threadIdx.x == 0) mean = sum / group_size;
    __syncthreads();

    float squares = 0;
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        float delta = x[base + j] - mean;
        squares += delta * delta;
    }
    squares = block_reduce(squares);
    if (threadIdx.x == 0) inv_std = rsqrtf(squares / group_size + 1e-5f);
    __syncthreads();
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        int64_t i = base + j;
        float normalized = (x[i] - mean) * inv_std;
        y[i] = normalized;
    }
}

__global__ void linear_kernel(
    const float* x,
    const float* bmm_weight,
    const float* bmm_bias,
    float* linear_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    x += instance * 256;
    bmm_weight += instance * 131072;
    bmm_bias += instance * 1024;
    linear_out += instance * 2048;

    int row = i / 1024 % 2, col = i % 1024;
    int batch = i / 2048;
    float sum = bmm_bias[col];
    for (int j = 0; j < 128; ++j)
        sum += x[batch * 256 + row * 128 + j * 1]
             * bmm_weight[batch * 131072 + j * 1 + col * 128];
    linear_out[i] = sum;
}

__global__ void add_kernel(const float* y, const float* batch_norm_out, float* add_out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    y += instance * 2048;
    batch_norm_out += instance * 2048;
    add_out += instance * 2048;

    add_out[i] = batch_norm_out[i] + y[i];
}

__global__ void output_kernel(const float* y, const float* add_out, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    y += instance * 2048;
    add_out += instance * 2048;
    out += instance * 2048;

    out[i] = add_out[i] * y[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2048 ||
        inputs[0].count != 256 ||
        inputs[1].count != 2048 ||
        inputs[2].count != 131072 ||
        inputs[3].count != 1024) return;
    const float* x = inputs[0].fp32();  // [2, 128]
    const float* y = inputs[1].fp32();  // [2, 1024]
    const float* bmm_weight = inputs[2].fp32();  // [1024, 128]
    const float* bmm_bias = inputs[3].fp32();  // [1024]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 6144 * instances, stream) != cudaSuccess)
        return;

    // addmm
    float* linear_out = scratch;
    linear_kernel<<<8 * instances, 256, 0, stream>>>(x, bmm_weight, bmm_bias, linear_out);

    // Normalize features or channels
    float* batch_norm_out = scratch + 2048LL * instances;
    group_norm<<<2 * instances, 256, 0, stream>>>(linear_out, batch_norm_out);

    // add
    float* add_out = scratch + 4096LL * instances;
    add_kernel<<<8 * instances, 256, 0, stream>>>(y, batch_norm_out, add_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(y, add_out, out);
    cudaFreeAsync(scratch, stream);
}
