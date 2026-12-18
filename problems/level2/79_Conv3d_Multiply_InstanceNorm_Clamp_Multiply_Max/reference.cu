#include "problem.cuh"

__device__ double reduce_max(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    return x[best * stride];
}

struct Volume {
    int depth, height, width;
    __device__ int size() const { return depth * height * width; }
    __device__ int index(int z, int y, int x) const {
        return (z * height + y) * width + x;
    }
};

struct Window {
    Volume input, output, kernel, stride, padding, dilation;

    __device__ int coordinate(int out, int tap, int step, int pad, int gap, bool transpose) const {
        if (!transpose) return out * step - pad + tap * gap;
        int pos = out + pad - tap * gap;
        return pos % step == 0 ? pos / step : -1;
    }

    __device__ int sample(int i, int tap, bool transpose) const {
        int x = coordinate(i % output.width, tap % kernel.width,
                           stride.width, padding.width, dilation.width, transpose);
        int y = coordinate(i / output.width % output.height, tap / kernel.width % kernel.height,
                           stride.height, padding.height, dilation.height, transpose);
        int z = coordinate(i / (output.width * output.height), tap / (kernel.width * kernel.height),
                           stride.depth, padding.depth, dilation.depth, transpose);
        if (x < 0 || x >= input.width || y < 0 || y >= input.height || z < 0 || z >= input.depth)
            return -1;
        return input.index(z, y, x);
    }
};

__device__ float convolution(int i, const float* x, const float* weights, const float* bias,
                             Window window, int channels, int filters, int groups, bool transpose) {
    int plane = i / window.output.size();
    int batch = plane / filters;
    int filter = plane % filters;
    int first = filter / (filters / groups) * (channels / groups);
    float sum = bias ? bias[filter] : 0;
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, transpose);
        if (pos < 0) continue;
        for (int c = 0; c < channels / groups; ++c) {
            int pair = transpose ? (first + c) * (filters / groups) + filter % (filters / groups)
                                 : filter * (channels / groups) + c;
            int offset = (batch * channels + first + c) * window.input.size();
            sum += x[offset + pos] * weights[pair * window.kernel.size() + tap];
        }
    }
    return sum;
}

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
    constexpr int group_size = 1000;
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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 125;
    int i = (blockIdx.x % 125) * blockDim.x + threadIdx.x;
    x += instance * 10368;
    conv_weight += instance * 1296;
    conv_bias += instance * 16;
    convolution_out += instance * 32000;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                3, 16, 1, false);
}

__global__ void mul_kernel(const float* multiplier, const float* convolution_out, float* mul_out) {
    int64_t instance = blockIdx.x / 125;
    int i = (blockIdx.x % 125) * blockDim.x + threadIdx.x;
    multiplier += instance * 16;
    convolution_out += instance * 32000;
    mul_out += instance * 32000;

    mul_out[i] = convolution_out[i] * multiplier[i / 1000 % 16];
}

__global__ void clamp_kernel(const float* batch_norm_out, float* clamp_out) {
    int64_t instance = blockIdx.x / 125;
    int i = (blockIdx.x % 125) * blockDim.x + threadIdx.x;
    batch_norm_out += instance * 32000;
    clamp_out += instance * 32000;

    clamp_out[i] = fminf(1.0f, fmaxf(-1.0f, batch_norm_out[i]));
}

__global__ void mul_out_2_kernel(const float* multiplier, const float* clamp_out, float* mul_out_2) {
    int64_t instance = blockIdx.x / 125;
    int i = (blockIdx.x % 125) * blockDim.x + threadIdx.x;
    multiplier += instance * 16;
    clamp_out += instance * 32000;
    mul_out_2 += instance * 32000;

    mul_out_2[i] = clamp_out[i] * multiplier[i / 1000 % 16];
}

__global__ void output_kernel(const float* mul_out_2, float* out) {
    int64_t instance = blockIdx.x / 8;
    int i = (blockIdx.x % 8) * blockDim.x + threadIdx.x;
    if (i >= 2000) return;
    mul_out_2 += instance * 32000;
    out += instance * 2000;

    out[i] = reduce_max(mul_out_2 + i / 1000 * 16000 + i % 1000, 16, 1000);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 16 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    const float* x = inputs[0].fp32();  // [2, 3, 12, 12, 12]
    const float* multiplier = inputs[1].fp32();  // [16, 1, 1, 1]
    const float* conv_weight = inputs[2].fp32();  // [16, 3, 3, 3, 3]
    const float* conv_bias = inputs[3].fp32();  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 160000 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<125 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // mul
    float* mul_out = scratch + 32000LL * instances;
    mul_kernel<<<125 * instances, 256, 0, stream>>>(multiplier, convolution_out, mul_out);

    // Normalize features or channels
    float* batch_norm_out = scratch + 64000LL * instances;
    group_norm<<<32 * instances, 256, 0, stream>>>(mul_out, batch_norm_out);

    // clamp
    float* clamp_out = scratch + 96000LL * instances;
    clamp_kernel<<<125 * instances, 256, 0, stream>>>(batch_norm_out, clamp_out);

    // mul
    float* mul_out_2 = scratch + 128000LL * instances;
    mul_out_2_kernel<<<125 * instances, 256, 0, stream>>>(multiplier, clamp_out, mul_out_2);

    // max
    float* out = output.fp32();
    output_kernel<<<8 * instances, 256, 0, stream>>>(mul_out_2, out);
    cudaFreeAsync(scratch, stream);
}
