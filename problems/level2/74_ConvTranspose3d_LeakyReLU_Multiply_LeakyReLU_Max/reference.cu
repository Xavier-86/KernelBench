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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 3456;
    int i = (blockIdx.x % 3456) * blockDim.x + threadIdx.x;
    x += instance * 55296;
    conv_transpose_weight += instance * 13824;
    conv_transpose_bias += instance * 32;
    convolution_out += instance * 884736;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                16, 32, 1, true);
}

__global__ void leaky_relu_kernel(const float* convolution_out, float* leaky_relu_out) {
    int64_t instance = blockIdx.x / 3456;
    int i = (blockIdx.x % 3456) * blockDim.x + threadIdx.x;
    convolution_out += instance * 884736;
    leaky_relu_out += instance * 884736;

    leaky_relu_out[i] = convolution_out[i] >= 0 ? convolution_out[i] : 0.2f * convolution_out[i];
}

__global__ void mul_kernel(const float* multiplier, const float* leaky_relu_out, float* mul_out) {
    int64_t instance = blockIdx.x / 3456;
    int i = (blockIdx.x % 3456) * blockDim.x + threadIdx.x;
    multiplier += instance * 32;
    leaky_relu_out += instance * 884736;
    mul_out += instance * 884736;

    mul_out[i] = leaky_relu_out[i] * multiplier[i / 13824 % 32];
}

__global__ void leaky_relu_out_2_kernel(const float* mul_out, float* leaky_relu_out_2) {
    int64_t instance = blockIdx.x / 3456;
    int i = (blockIdx.x % 3456) * blockDim.x + threadIdx.x;
    mul_out += instance * 884736;
    leaky_relu_out_2 += instance * 884736;

    leaky_relu_out_2[i] = mul_out[i] >= 0 ? mul_out[i] : 0.2f * mul_out[i];
}

__global__ void output_kernel(const float* leaky_relu_out_2, float* out) {
    int64_t instance = blockIdx.x / 432;
    int i = (blockIdx.x % 432) * blockDim.x + threadIdx.x;
    leaky_relu_out_2 += instance * 884736;
    out += instance * 110592;

    out[i] = pool(i, leaky_relu_out_2, Window{{24, 24, 24}, {12, 12, 12}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 110592 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 32 ||
        inputs[2].count != 13824 ||
        inputs[3].count != 32) return;
    const float* x = inputs[0].fp32();  // [2, 16, 12, 12, 12]
    const float* multiplier = inputs[1].fp32();  // [32, 1, 1, 1]
    const float* conv_transpose_weight = inputs[2].fp32();  // [16, 32, 3, 3, 3]
    const float* conv_transpose_bias = inputs[3].fp32();  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 3538944 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<3456 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // leaky_relu
    float* leaky_relu_out = scratch + 884736LL * instances;
    leaky_relu_kernel<<<3456 * instances, 256, 0, stream>>>(convolution_out, leaky_relu_out);

    // mul
    float* mul_out = scratch + 1769472LL * instances;
    mul_kernel<<<3456 * instances, 256, 0, stream>>>(multiplier, leaky_relu_out, mul_out);

    // leaky_relu
    float* leaky_relu_out_2 = scratch + 2654208LL * instances;
    leaky_relu_out_2_kernel<<<3456 * instances, 256, 0, stream>>>(mul_out, leaky_relu_out_2);

    // max_pool3d_with_indices
    float* out = output.fp32();
    output_kernel<<<432 * instances, 256, 0, stream>>>(leaky_relu_out_2, out);
    cudaFreeAsync(scratch, stream);
}
