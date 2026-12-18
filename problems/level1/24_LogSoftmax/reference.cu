#include "problem.cuh"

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
        y[i] = (x[i] - peak) - logf(total);
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    row_softmax<<<output.shape[0] * output.instances, 256, 0, stream>>>(
        inputs[0].fp32(), output.fp32(), output.shape[1]);
}
