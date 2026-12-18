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

__global__ void group_norm(const float* x, float* y, const float* weight, const float* bias) {
    constexpr int group_size = 2112;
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
        int c = (i / 1056) % 16;
        int64_t param = (blockIdx.x / 16) * 16LL + c;
        float normalized = (x[i] - mean) * inv_std;
        y[i] = normalized * weight[param] + bias[param];
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 33792 ||
        inputs[0].count != 33792 ||
        inputs[1].count != 16 ||
        inputs[2].count != 16) return;
    const float* x = inputs[0].fp32();  // [2, 16, 32, 33]
    const float* gn_weight = inputs[1].fp32();  // [16]
    const float* gn_bias = inputs[2].fp32();  // [16]

    // native_group_norm
    float* out = output.fp32();
    group_norm<<<16 * instances, 256, 0, stream>>>(x, out, gn_weight, gn_bias);
}
