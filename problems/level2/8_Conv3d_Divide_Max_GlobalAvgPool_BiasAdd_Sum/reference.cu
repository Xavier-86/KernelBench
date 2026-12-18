#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__device__ double reduce_sum(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum;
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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 125;
    int i = (blockIdx.x % 125) * blockDim.x + threadIdx.x;
    x += instance * 27648;
    conv_weight += instance * 3456;
    conv_bias += instance * 16;
    convolution_out += instance * 32000;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                8, 16, 1, false);
}

__global__ void div_kernel(const float* convolution_out, float* div_out) {
    int64_t instance = blockIdx.x / 125;
    int i = (blockIdx.x % 125) * blockDim.x + threadIdx.x;
    convolution_out += instance * 32000;
    div_out += instance * 32000;

    div_out[i] = convolution_out[i] / 2.0f;
}

__global__ void max_pool3d_kernel(const float* div_out, float* max_pool3d_out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    if (i >= 4000) return;
    div_out += instance * 32000;
    max_pool3d_out += instance * 4000;

    max_pool3d_out[i] = pool(i, div_out, Window{{10, 10, 10}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
}

__global__ void mean_kernel(const float* max_pool3d_out, float* mean_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    max_pool3d_out += instance * 4000;
    mean_out += instance * 32;

    mean_out[i] = reduce_mean(max_pool3d_out + i / 1 * 125 + i % 1, 125, 1);
}

__global__ void add_kernel(const float* bias, const float* mean_out, float* add_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    bias += instance * 16;
    mean_out += instance * 32;
    add_out += instance * 32;

    add_out[i] = mean_out[i] + bias[i / 1 % 16];
}

__global__ void output_kernel(const float* add_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    add_out += instance * 32;
    out += instance * 2;

    out[i] = reduce_sum(add_out + i / 1 * 16 + i % 1, 16, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 16 ||
        inputs[2].count != 3456 ||
        inputs[3].count != 16) return;
    const float* x = inputs[0].fp32();  // [2, 8, 12, 12, 12]
    const float* bias = inputs[1].fp32();  // [16, 1, 1, 1]
    const float* conv_weight = inputs[2].fp32();  // [16, 8, 3, 3, 3]
    const float* conv_bias = inputs[3].fp32();  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 68064 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<125 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // div
    float* div_out = scratch + 32000LL * instances;
    div_kernel<<<125 * instances, 256, 0, stream>>>(convolution_out, div_out);

    // max_pool3d_with_indices
    float* max_pool3d_out = scratch + 64000LL * instances;
    max_pool3d_kernel<<<16 * instances, 256, 0, stream>>>(div_out, max_pool3d_out);

    // mean
    float* mean_out = scratch + 68000LL * instances;
    mean_kernel<<<instances, 32, 0, stream>>>(max_pool3d_out, mean_out);

    // add
    float* add_out = scratch + 68032LL * instances;
    add_kernel<<<instances, 32, 0, stream>>>(bias, mean_out, add_out);

    // sum
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(add_out, out);
    cudaFreeAsync(scratch, stream);
}
