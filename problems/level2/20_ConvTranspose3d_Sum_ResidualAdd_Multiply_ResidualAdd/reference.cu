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
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    x += instance * 110592;
    conv_transpose_weight += instance * 55296;
    conv_transpose_bias += instance * 64;
    convolution_out += instance * 1769472;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {24, 24, 24}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                32, 64, 1, true);
}

__global__ void add_kernel(const float* bias, const float* convolution_out, float* add_out) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    bias += instance * 64;
    convolution_out += instance * 1769472;
    add_out += instance * 1769472;

    add_out[i] = convolution_out[i] + bias[i / 13824 % 64];
}

__global__ void add_out_2_kernel(const float* convolution_out, const float* add_out, float* add_out_2) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    convolution_out += instance * 1769472;
    add_out += instance * 1769472;
    add_out_2 += instance * 1769472;

    add_out_2[i] = add_out[i] + convolution_out[i];
}

__global__ void mul_kernel(const float* convolution_out, const float* add_out_2, float* mul_out) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    convolution_out += instance * 1769472;
    add_out_2 += instance * 1769472;
    mul_out += instance * 1769472;

    mul_out[i] = add_out_2[i] * convolution_out[i];
}

__global__ void output_kernel(const float* convolution_out, const float* mul_out, float* out) {
    int64_t instance = blockIdx.x / 6912;
    int i = (blockIdx.x % 6912) * blockDim.x + threadIdx.x;
    convolution_out += instance * 1769472;
    mul_out += instance * 1769472;
    out += instance * 1769472;

    out[i] = mul_out[i] + convolution_out[i];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1769472 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 64 ||
        inputs[2].count != 55296 ||
        inputs[3].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 32, 12, 12, 12]
    const float* bias = inputs[1].fp32();  // [64, 1, 1, 1]
    const float* conv_transpose_weight = inputs[2].fp32();  // [32, 64, 3, 3, 3]
    const float* conv_transpose_bias = inputs[3].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 7077888 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<6912 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // add
    float* add_out = scratch + 1769472LL * instances;
    add_kernel<<<6912 * instances, 256, 0, stream>>>(bias, convolution_out, add_out);

    // add
    float* add_out_2 = scratch + 3538944LL * instances;
    add_out_2_kernel<<<6912 * instances, 256, 0, stream>>>(convolution_out, add_out, add_out_2);

    // mul
    float* mul_out = scratch + 5308416LL * instances;
    mul_kernel<<<6912 * instances, 256, 0, stream>>>(convolution_out, add_out_2, mul_out);

    // add
    float* out = output.fp32();
    output_kernel<<<6912 * instances, 256, 0, stream>>>(convolution_out, mul_out, out);
    cudaFreeAsync(scratch, stream);
}
