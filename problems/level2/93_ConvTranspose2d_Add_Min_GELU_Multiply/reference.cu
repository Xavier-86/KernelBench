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

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 676;
    int i = (blockIdx.x % 676) * blockDim.x + threadIdx.x;
    x += instance * 18432;
    conv_transpose_weight += instance * 131072;
    conv_transpose_bias += instance * 128;
    convolution_out += instance * 173056;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{1, 12, 12}, {1, 26, 26}, {1, 4, 4}, {1, 2, 2}, {0, 0, 0}, {1, 1, 1}},
                64, 128, 1, true);
}

__global__ void add_kernel(const float* convolution_out, float* add_out) {
    int64_t instance = blockIdx.x / 676;
    int i = (blockIdx.x % 676) * blockDim.x + threadIdx.x;
    convolution_out += instance * 173056;
    add_out += instance * 173056;

    add_out[i] = convolution_out[i] + 0.5f;
}

__global__ void minimum_kernel(const float* add_out, float* minimum_out) {
    int64_t instance = blockIdx.x / 676;
    int i = (blockIdx.x % 676) * blockDim.x + threadIdx.x;
    add_out += instance * 173056;
    minimum_out += instance * 173056;

    minimum_out[i] = fminf(add_out[i], 0.0f);
}

__global__ void gelu_kernel(const float* minimum_out, float* gelu_out) {
    int64_t instance = blockIdx.x / 676;
    int i = (blockIdx.x % 676) * blockDim.x + threadIdx.x;
    minimum_out += instance * 173056;
    gelu_out += instance * 173056;

    gelu_out[i] = gelu(minimum_out[i]);
}

__global__ void output_kernel(const float* gelu_out, float* out) {
    int64_t instance = blockIdx.x / 676;
    int i = (blockIdx.x % 676) * blockDim.x + threadIdx.x;
    gelu_out += instance * 173056;
    out += instance * 173056;

    out[i] = gelu_out[i] * 2.0f;
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 173056 ||
        inputs[0].count != 18432 ||
        inputs[1].count != 131072 ||
        inputs[2].count != 128) return;
    const float* x = inputs[0].fp32();  // [2, 64, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [64, 128, 4, 4]
    const float* conv_transpose_bias = inputs[2].fp32();  // [128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 692224 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<676 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // add
    float* add_out = scratch + 173056LL * instances;
    add_kernel<<<676 * instances, 256, 0, stream>>>(convolution_out, add_out);

    // minimum
    float* minimum_out = scratch + 346112LL * instances;
    minimum_kernel<<<676 * instances, 256, 0, stream>>>(add_out, minimum_out);

    // gelu
    float* gelu_out = scratch + 519168LL * instances;
    gelu_kernel<<<676 * instances, 256, 0, stream>>>(minimum_out, gelu_out);

    // mul
    float* out = output.fp32();
    output_kernel<<<676 * instances, 256, 0, stream>>>(gelu_out, out);
    cudaFreeAsync(scratch, stream);
}
