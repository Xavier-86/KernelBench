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

__device__ float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 500;
    int i = (blockIdx.x % 500) * blockDim.x + threadIdx.x;
    x += instance * 110592;
    conv_weight += instance * 55296;
    conv_bias += instance * 64;
    convolution_out += instance * 128000;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{12, 12, 12}, {10, 10, 10}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                32, 64, 1, false);
}

__global__ void mish_kernel(const float* convolution_out, float* mish_out) {
    int64_t instance = blockIdx.x / 500;
    int i = (blockIdx.x % 500) * blockDim.x + threadIdx.x;
    convolution_out += instance * 128000;
    mish_out += instance * 128000;

    mish_out[i] = convolution_out[i] * tanhf(softplus(convolution_out[i]));
}

__global__ void output_kernel(const float* mish_out, float* out) {
    int64_t instance = blockIdx.x / 500;
    int i = (blockIdx.x % 500) * blockDim.x + threadIdx.x;
    mish_out += instance * 128000;
    out += instance * 128000;

    out[i] = tanhf(mish_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 128000 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 55296 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 32, 12, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [64, 32, 3, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 256000 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<500 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // mish
    float* mish_out = scratch + 128000LL * instances;
    mish_kernel<<<500 * instances, 256, 0, stream>>>(convolution_out, mish_out);

    // tanh
    float* out = output.fp32();
    output_kernel<<<500 * instances, 256, 0, stream>>>(mish_out, out);
    cudaFreeAsync(scratch, stream);
}
