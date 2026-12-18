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

__global__ void convolution_kernel(
    const float* x,
    const float* depthwise_weight,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 36;
    int i = (blockIdx.x % 36) * blockDim.x + threadIdx.x;
    x += instance * 9216;
    depthwise_weight += instance * 72;
    convolution_out += instance * 9216;

    convolution_out[i] = convolution(i, x, depthwise_weight, nullptr,
                Window{{1, 24, 24}, {1, 24, 24}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}},
                8, 8, 8, false);
}

__global__ void output_kernel(const float* pointwise_weight, const float* convolution_out, float* out) {
    int64_t instance = blockIdx.x / 36;
    int i = (blockIdx.x % 36) * blockDim.x + threadIdx.x;
    pointwise_weight += instance * 64;
    convolution_out += instance * 9216;
    out += instance * 9216;

    out[i] = convolution(i, convolution_out, pointwise_weight, nullptr,
                Window{{1, 24, 24}, {1, 24, 24}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                8, 8, 1, false);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 9216 ||
        inputs[0].count != 9216 ||
        inputs[1].count != 72 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 8, 24, 24]
    const float* depthwise_weight = inputs[1].fp32();  // [8, 1, 3, 3]
    const float* pointwise_weight = inputs[2].fp32();  // [8, 8, 1, 1]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 9216 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<36 * instances, 256, 0, stream>>>(x, depthwise_weight, convolution_out);

    // convolution
    float* out = output.fp32();
    output_kernel<<<36 * instances, 256, 0, stream>>>(pointwise_weight, convolution_out, out);
    cudaFreeAsync(scratch, stream);
}
