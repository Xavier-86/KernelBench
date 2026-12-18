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

__device__ float pool(int i, const float* x, Window window, bool average) {
    int base = i / window.output.size() * window.input.size();
    float value = average ? 0 : -__int_as_float(0x7f800000);
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, false);
        if (pos >= 0)
            value = average ? value + x[base + pos] : fmaxf(value, x[base + pos]);
    }
    return average ? value / window.kernel.size() : value;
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

__global__ void group_norm(const float* x, float* y, const float* weight, const float* bias) {
    constexpr int group_size = 784;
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
        int c = (i / 49) % 128;
        int64_t param = (blockIdx.x / 16) * 128LL + c;
        float normalized = (x[i] - mean) * inv_std;
        y[i] = normalized * weight[param] + bias[param];
    }
}

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 196;
    int i = (blockIdx.x % 196) * blockDim.x + threadIdx.x;
    x += instance * 18432;
    conv_transpose_weight += instance * 204800;
    conv_transpose_bias += instance * 128;
    convolution_out += instance * 50176;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{1, 12, 12}, {1, 14, 14}, {1, 5, 5}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                64, 128, 1, true);
}

__global__ void batch_norm_kernel(
    const float* batch_norm_weight,
    const float* batch_norm_bias,
    const float* batch_norm_running_mean,
    const float* batch_norm_running_var,
    const float* convolution_out,
    float* batch_norm_out) {
    int64_t instance = blockIdx.x / 196;
    int i = (blockIdx.x % 196) * blockDim.x + threadIdx.x;
    batch_norm_weight += instance * 128;
    batch_norm_bias += instance * 128;
    batch_norm_running_mean += instance * 128;
    batch_norm_running_var += instance * 128;
    convolution_out += instance * 50176;
    batch_norm_out += instance * 50176;

    int c = i / 196 % 128;
    batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
}

__global__ void tanh_kernel(const float* batch_norm_out, float* tanh_out) {
    int64_t instance = blockIdx.x / 196;
    int i = (blockIdx.x % 196) * blockDim.x + threadIdx.x;
    batch_norm_out += instance * 50176;
    tanh_out += instance * 50176;

    tanh_out[i] = tanhf(batch_norm_out[i]);
}

__global__ void max_pool2d_kernel(const float* tanh_out, float* max_pool2d_out) {
    int64_t instance = blockIdx.x / 49;
    int i = (blockIdx.x % 49) * blockDim.x + threadIdx.x;
    tanh_out += instance * 50176;
    max_pool2d_out += instance * 12544;

    max_pool2d_out[i] = pool(i, tanh_out, Window{{1, 14, 14}, {1, 7, 7}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 12544 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 204800 ||
        inputs[2].count != 128 ||
        inputs[3].count != 128 ||
        inputs[4].count != 128 ||
        inputs[5].count != 128 ||
        inputs[6].count != 128 ||
        inputs[7].count != 1 ||
        inputs[8].count != 128 ||
        inputs[9].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [64, 128, 5, 5]
    const float* conv_transpose_bias = inputs[2].fp32();  // [128]
    const float* batch_norm_weight = inputs[3].fp32();  // [128]
    const float* batch_norm_bias = inputs[4].fp32();  // [128]
    const float* batch_norm_running_mean = inputs[5].fp32();  // [128]
    const float* batch_norm_running_var = inputs[6].fp32();  // [128]
    const float* group_norm_weight = inputs[8].fp32();  // [128]
    const float* group_norm_bias = inputs[9].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 163072 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<196 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // Batch normalization with supplied statistics
    float* batch_norm_out = scratch + 50176LL * instances;
    batch_norm_kernel<<<196 * instances, 256, 0, stream>>>(
        batch_norm_weight, batch_norm_bias, batch_norm_running_mean, batch_norm_running_var, convolution_out, batch_norm_out);

    // tanh
    float* tanh_out = scratch + 100352LL * instances;
    tanh_kernel<<<196 * instances, 256, 0, stream>>>(batch_norm_out, tanh_out);

    // max_pool2d_with_indices
    float* max_pool2d_out = scratch + 150528LL * instances;
    max_pool2d_kernel<<<49 * instances, 256, 0, stream>>>(tanh_out, max_pool2d_out);

    // native_group_norm
    float* out = output.fp32();
    group_norm<<<16 * instances, 256, 0, stream>>>(max_pool2d_out, out, group_norm_weight, group_norm_bias);
    cudaFreeAsync(scratch, stream);
}
