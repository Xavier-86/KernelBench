#include "problem.cuh"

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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    x += instance * 2304;
    conv_weight += instance * 4608;
    conv_bias += instance * 64;
    convolution_out += instance * 12800;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                8, 64, 1, false);
}

__global__ void avg_pool2d_kernel(const float* convolution_out, float* avg_pool2d_out) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    convolution_out += instance * 12800;
    avg_pool2d_out += instance * 512;

    avg_pool2d_out[i] = pool(i, convolution_out, Window{{1, 10, 10}, {1, 2, 2}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, {1, 1, 1}}, true);
}

__global__ void sigmoid_kernel(const float* avg_pool2d_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 2;
    int i = (blockIdx.x % 2) * blockDim.x + threadIdx.x;
    avg_pool2d_out += instance * 512;
    sigmoid_out += instance * 512;

    sigmoid_out[i] = sigmoid(avg_pool2d_out[i]);
}

__global__ void output_kernel(const float* sigmoid_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    sigmoid_out += instance * 512;
    out += instance * 2;

    out[i] = reduce_sum(sigmoid_out + i / 1 * 256 + i % 1, 256, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 2 ||
        inputs[0].count != 2304 ||
        inputs[1].count != 4608 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 8, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [64, 8, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 13824 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<50 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // avg_pool2d
    float* avg_pool2d_out = scratch + 12800LL * instances;
    avg_pool2d_kernel<<<2 * instances, 256, 0, stream>>>(convolution_out, avg_pool2d_out);

    // sigmoid
    float* sigmoid_out = scratch + 13312LL * instances;
    sigmoid_kernel<<<2 * instances, 256, 0, stream>>>(avg_pool2d_out, sigmoid_out);

    // sum
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(sigmoid_out, out);
    cudaFreeAsync(scratch, stream);
}
