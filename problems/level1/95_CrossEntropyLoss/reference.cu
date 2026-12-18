#include "problem.cuh"

__global__ void output_kernel(const int64_t* targets, const float* log_softmax_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    targets += instance * 2;
    log_softmax_out += instance * 256;
    out += instance * 1;

    out[i] = -0.5f * (log_softmax_out[targets[0]] + log_softmax_out[128 + targets[1]]);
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
        y[i] = (x[i] - peak) - logf(total);
    }
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 2) return;
    const float* predictions = inputs[0].fp32();  // [2, 128]
    const int64_t* targets = static_cast<const int64_t*>(inputs[1].data);  // [2]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 256 * instances, stream) != cudaSuccess)
        return;

    // _log_softmax
    float* log_softmax_out = scratch;
    row_softmax<<<2 * instances, 256, 0, stream>>>(predictions, log_softmax_out, 128);

    // nll_loss_forward
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(targets, log_softmax_out, out);
    cudaFreeAsync(scratch, stream);
}
