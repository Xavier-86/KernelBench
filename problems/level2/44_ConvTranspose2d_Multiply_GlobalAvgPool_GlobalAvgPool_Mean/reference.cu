#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 576;
    int i = (blockIdx.x % 576) * blockDim.x + threadIdx.x;
    x += instance * 18432;
    conv_transpose_weight += instance * 73728;
    conv_transpose_bias += instance * 128;
    convolution_out += instance * 147456;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{1, 12, 12}, {1, 24, 24}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, {1, 1, 1}},
                64, 128, 1, true);
}

__global__ void mul_kernel(const float* convolution_out, float* mul_out) {
    int64_t instance = blockIdx.x / 576;
    int i = (blockIdx.x % 576) * blockDim.x + threadIdx.x;
    convolution_out += instance * 147456;
    mul_out += instance * 147456;

    mul_out[i] = convolution_out[i] * 0.5f;
}

__global__ void mean_kernel(const float* mul_out, float* mean_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    mul_out += instance * 147456;
    mean_out += instance * 256;

    mean_out[i] = reduce_mean(mul_out + i / 1 * 576 + i % 1, 576, 1);
}

__global__ void output_kernel(const float* mean_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    mean_out += instance * 256;
    out += instance * 256;

    out[i] = reduce_mean(mean_out + i / 1 * 1 + i % 1, 1, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 256 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 73728 ||
        inputs[2].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [64, 128, 3, 3]
    const float* conv_transpose_bias = inputs[2].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 295168 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<576 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // mul
    float* mul_out = scratch + 147456LL * instances;
    mul_kernel<<<576 * instances, 256, 0, stream>>>(convolution_out, mul_out);

    // mean
    float* mean_out = scratch + 294912LL * instances;
    mean_kernel<<<instances, 256, 0, stream>>>(mul_out, mean_out);

    // mean
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(mean_out, out);
    cudaFreeAsync(scratch, stream);
}
