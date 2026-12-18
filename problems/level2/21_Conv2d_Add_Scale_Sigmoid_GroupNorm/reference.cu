#include "problem.cuh"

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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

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
    constexpr int group_size = 400;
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
        int c = (i / 100) % 32;
        int64_t param = (blockIdx.x / 16) * 32LL + c;
        float normalized = (x[i] - mean) * inv_std;
        y[i] = normalized * weight[param] + bias[param];
    }
}

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 25;
    int i = (blockIdx.x % 25) * blockDim.x + threadIdx.x;
    x += instance * 2304;
    conv_weight += instance * 2304;
    conv_bias += instance * 32;
    convolution_out += instance * 6400;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                8, 32, 1, false);
}

__global__ void add_kernel(const float* bias, const float* convolution_out, float* add_out) {
    int64_t instance = blockIdx.x / 25;
    int i = (blockIdx.x % 25) * blockDim.x + threadIdx.x;
    bias += instance * 32;
    convolution_out += instance * 6400;
    add_out += instance * 6400;

    add_out[i] = convolution_out[i] + bias[i / 100 % 32];
}

__global__ void mul_kernel(const float* scale, const float* add_out, float* mul_out) {
    int64_t instance = blockIdx.x / 25;
    int i = (blockIdx.x % 25) * blockDim.x + threadIdx.x;
    scale += instance * 32;
    add_out += instance * 6400;
    mul_out += instance * 6400;

    mul_out[i] = add_out[i] * scale[i / 100 % 32];
}

__global__ void sigmoid_kernel(const float* mul_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 25;
    int i = (blockIdx.x % 25) * blockDim.x + threadIdx.x;
    mul_out += instance * 6400;
    sigmoid_out += instance * 6400;

    sigmoid_out[i] = sigmoid(mul_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 6400 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 32 ||
        inputs[2].count != 32 ||
        inputs[3].count != 2304 ||
        inputs[4].count != 32 ||
        inputs[5].count != 32 ||
        inputs[6].count != 32) return;
    const float* x = inputs[0].fp32();  // [2, 8, 12, 12]
    const float* bias = inputs[1].fp32();  // [32, 1, 1]
    const float* scale = inputs[2].fp32();  // [32, 1, 1]
    const float* conv_weight = inputs[3].fp32();  // [32, 8, 3, 3]
    const float* conv_bias = inputs[4].fp32();  // [32]
    const float* group_norm_weight = inputs[5].fp32();  // [32]
    const float* group_norm_bias = inputs[6].fp32();  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 25600 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<25 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // add
    float* add_out = scratch + 6400LL * instances;
    add_kernel<<<25 * instances, 256, 0, stream>>>(bias, convolution_out, add_out);

    // mul
    float* mul_out = scratch + 12800LL * instances;
    mul_kernel<<<25 * instances, 256, 0, stream>>>(scale, add_out, mul_out);

    // sigmoid
    float* sigmoid_out = scratch + 19200LL * instances;
    sigmoid_kernel<<<25 * instances, 256, 0, stream>>>(mul_out, sigmoid_out);

    // native_group_norm
    float* out = output.fp32();
    group_norm<<<16 * instances, 256, 0, stream>>>(sigmoid_out, out, group_norm_weight, group_norm_bias);
    cudaFreeAsync(scratch, stream);
}
