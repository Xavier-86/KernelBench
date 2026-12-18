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

__global__ void avg_pool3d_kernel(const float* x, float* avg_pool3d_out) {
    int64_t instance = blockIdx.x / 54;
    int i = (blockIdx.x % 54) * blockDim.x + threadIdx.x;
    x += instance * 110592;
    avg_pool3d_out += instance * 13824;

    avg_pool3d_out[i] = pool(i, x, Window{{12, 12, 12}, {6, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
}

__global__ void convolution_kernel(
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    const float* avg_pool3d_out,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 864;
    int i = (blockIdx.x % 864) * blockDim.x + threadIdx.x;
    conv_transpose_weight += instance * 55296;
    conv_transpose_bias += instance * 64;
    avg_pool3d_out += instance * 13824;
    convolution_out += instance * 221184;

    convolution_out[i] = convolution(i, avg_pool3d_out, conv_transpose_weight, conv_transpose_bias,
                Window{{6, 6, 6}, {12, 12, 12}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                32, 64, 1, true);
}

__global__ void clamp_kernel(const float* convolution_out, float* clamp_out) {
    int64_t instance = blockIdx.x / 864;
    int i = (blockIdx.x % 864) * blockDim.x + threadIdx.x;
    convolution_out += instance * 221184;
    clamp_out += instance * 221184;

    clamp_out[i] = fminf(1.0f, fmaxf(0.0f, convolution_out[i]));
}

__global__ void output_kernel(const float* scale, const float* softmax_out, float* out) {
    int64_t instance = blockIdx.x / 864;
    int i = (blockIdx.x % 864) * blockDim.x + threadIdx.x;
    scale += instance * 64;
    softmax_out += instance * 221184;
    out += instance * 221184;

    out[i] = softmax_out[i] * scale[i / 1728 % 64];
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
    if (output.count != 221184 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 64 ||
        inputs[2].count != 55296 ||
        inputs[3].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 32, 12, 12, 12]
    const float* scale = inputs[1].fp32();  // [1, 64, 1, 1, 1]
    const float* conv_transpose_weight = inputs[2].fp32();  // [32, 64, 3, 3, 3]
    const float* conv_transpose_bias = inputs[3].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 677376 * instances, stream) != cudaSuccess)
        return;

    // avg_pool3d
    float* avg_pool3d_out = scratch;
    avg_pool3d_kernel<<<54 * instances, 256, 0, stream>>>(x, avg_pool3d_out);

    // convolution
    float* convolution_out = scratch + 13824LL * instances;
    convolution_kernel<<<864 * instances, 256, 0, stream>>>(
        conv_transpose_weight, conv_transpose_bias, avg_pool3d_out, convolution_out);

    // clamp
    float* clamp_out = scratch + 235008LL * instances;
    clamp_kernel<<<864 * instances, 256, 0, stream>>>(convolution_out, clamp_out);

    // _softmax
    float* softmax_out = scratch + 456192LL * instances;
    row_softmax<<<128 * instances, 256, 0, stream>>>(clamp_out, softmax_out, 1728);

    // mul
    float* out = output.fp32();
    output_kernel<<<864 * instances, 256, 0, stream>>>(scale, softmax_out, out);
    cudaFreeAsync(scratch, stream);
}
