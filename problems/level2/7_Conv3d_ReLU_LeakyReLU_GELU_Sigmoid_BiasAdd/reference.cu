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

__device__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678f)); }

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 250;
    int i = (blockIdx.x % 250) * blockDim.x + threadIdx.x;
    x += instance * 27648;
    conv_weight += instance * 6912;
    conv_bias += instance * 32;
    convolution_out += instance * 64000;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                8, 32, 1, false);
}

__global__ void relu_kernel(const float* convolution_out, float* relu_out) {
    int64_t instance = blockIdx.x / 250;
    int i = (blockIdx.x % 250) * blockDim.x + threadIdx.x;
    convolution_out += instance * 64000;
    relu_out += instance * 64000;

    relu_out[i] = fmaxf(0.f, convolution_out[i]);
}

__global__ void leaky_relu_kernel(const float* relu_out, float* leaky_relu_out) {
    int64_t instance = blockIdx.x / 250;
    int i = (blockIdx.x % 250) * blockDim.x + threadIdx.x;
    relu_out += instance * 64000;
    leaky_relu_out += instance * 64000;

    leaky_relu_out[i] = relu_out[i] >= 0 ? relu_out[i] : 0.01f * relu_out[i];
}

__global__ void gelu_kernel(const float* leaky_relu_out, float* gelu_out) {
    int64_t instance = blockIdx.x / 250;
    int i = (blockIdx.x % 250) * blockDim.x + threadIdx.x;
    leaky_relu_out += instance * 64000;
    gelu_out += instance * 64000;

    gelu_out[i] = gelu(leaky_relu_out[i]);
}

__global__ void sigmoid_kernel(const float* gelu_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 250;
    int i = (blockIdx.x % 250) * blockDim.x + threadIdx.x;
    gelu_out += instance * 64000;
    sigmoid_out += instance * 64000;

    sigmoid_out[i] = sigmoid(gelu_out[i]);
}

__global__ void output_kernel(const float* bias, const float* sigmoid_out, float* out) {
    int64_t instance = blockIdx.x / 250;
    int i = (blockIdx.x % 250) * blockDim.x + threadIdx.x;
    bias += instance * 32;
    sigmoid_out += instance * 64000;
    out += instance * 64000;

    out[i] = sigmoid_out[i] + bias[i / 1000 % 32];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 64000 ||
        inputs[0].count != 27648 ||
        inputs[1].count != 32 ||
        inputs[2].count != 6912 ||
        inputs[3].count != 32) return;
    const float* x = inputs[0].fp32();  // [2, 8, 12, 12, 12]
    const float* bias = inputs[1].fp32();  // [32, 1, 1, 1]
    const float* conv_weight = inputs[2].fp32();  // [32, 8, 3, 3, 3]
    const float* conv_bias = inputs[3].fp32();  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 320000 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<250 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // relu
    float* relu_out = scratch + 64000LL * instances;
    relu_kernel<<<250 * instances, 256, 0, stream>>>(convolution_out, relu_out);

    // leaky_relu
    float* leaky_relu_out = scratch + 128000LL * instances;
    leaky_relu_kernel<<<250 * instances, 256, 0, stream>>>(relu_out, leaky_relu_out);

    // gelu
    float* gelu_out = scratch + 192000LL * instances;
    gelu_kernel<<<250 * instances, 256, 0, stream>>>(leaky_relu_out, gelu_out);

    // sigmoid
    float* sigmoid_out = scratch + 256000LL * instances;
    sigmoid_kernel<<<250 * instances, 256, 0, stream>>>(gelu_out, sigmoid_out);

    // add
    float* out = output.fp32();
    output_kernel<<<250 * instances, 256, 0, stream>>>(bias, sigmoid_out, out);
    cudaFreeAsync(scratch, stream);
}
